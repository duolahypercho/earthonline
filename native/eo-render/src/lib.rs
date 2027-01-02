//! GPU-driven renderer for the native slice.
//!
//! All static geometry and every streamed building model live in one vertex
//! buffer and one index buffer. One storage buffer holds every object's AABB,
//! draw range, material index and LOD role; one holds the materials; three
//! texture arrays hold the authored kit's albedo, normal and ORM maps. Each
//! frame two compute dispatches run: the LOD pass updates every Blender
//! building's near/far state (the JS HLOD radii with hysteresis), then the
//! cull pass frustum-culls every object, applies its LOD role and writes
//! `DrawIndexedIndirect` commands into an opaque list and a transparent list.
//! The render pass draws each list with one `multi_draw_indexed_indirect_count`
//! (two pipelines: opaque, then alpha-blended glass). The CPU never loops over
//! objects per frame. Without the indirect count the same compacted lists are
//! drawn to a bound the CPU knows, the slots past the cull's count cleared to
//! empty draws: read back from the counts (counted.rs), or with
//! `--bounded-draws` from the culls' guards (bounds.rs); see
//! `GpuContext::draw_lists` for the precedence.

pub mod agents; // agents
pub mod shader_src; // WGSL shader source loader (`--features disk-shaders`)
pub mod reload;
pub mod live_game; // (`EO_LIVE_GAME=1`) watched shaders in the real play frame
pub mod lab; // the resident shader lab: run-time toggles, the traced passes rebuilt (eo-app bench/lab.rs)
pub mod early_tests; // (`--glass-early-tests`, `--cutout-early-tests`) depth before shading
pub mod frame_order; // (`--frame-order`) some passes submitted at another place
mod uniform_dump; // the uniform blocks beside the shaders of `EO_PIPELINE_DUMP`
mod agents_contact; // (`--car-contact`) the cars' occlusion of the street round them
pub mod agents_dents; // (`--car-damage`, CM11) the dented cars' vertices follow their crash cages
pub mod agents_dents_rays; // (`--dented-car-rays`) and so do their traced copies
pub mod alloc;
pub mod gpu_turn; // EO_GPU_GATE: processes take turns on the GPU (benches side by side)
pub mod ambient; // the ambient volume (lighting)
pub mod ambient_bake; // the ambient volume's sky-visibility bake (lighting)
pub mod authored;
mod gltf_maps;
mod pbr_lighting;
pub use gltf_maps::configure_gltf_map_cache;
pub mod finish;
pub mod bounds; // compacted lists drawn with a bounded fixed count (no indirect count)
pub mod camera;
pub mod interior_meter;
pub mod interior_volumes;
pub mod clouds; // the cloud noise, blue noise and cloud-shadow map
pub mod cache_log; // how often what is kept over frames is thrown away
mod city_draws;
mod city_probe;
pub use city_probe::ShotCoverage;
pub mod counted; // the count-driven draws where MULTI_DRAW_INDIRECT_COUNT is missing (Metal)
pub mod brdf; // (`--ms-ggx`) the surface model's multiple-scattering term (SU1)
pub mod geom_polish; // (`--edge-round`, `--organic-warp`) global rounded-edge bevel & organic surface imperfection shaders
mod virtual_shadow;
pub mod shadow_merge; // (`--merge-caster-passes`) one pass per sun cascade
pub mod shadow_bounds; // the sun and far-shadow lists drawn no further than their culls can fill
pub mod settled_uniforms; // (`--settled-uniforms`) the shaders with the settings of the moment built in
pub mod small_tiles; // (`--small-tiles`) passes whose work falls on few tiles
#[cfg(test)]
mod same_look_tests; // a surface looks the same however its shader was compiled
pub mod indirect_calls; // (`--no-indirect-validation`) who checks the arguments of indirect draws
pub mod ao_chain; // (`--ao-chain`) the occlusion target's passes without their copies
pub mod icb_draws; // (`--icb-draws`) multi-draws through Metal indirect command buffers
pub mod micro_shadow; // (`--micro-shadow`) the material occlusion's shadow over the key light
pub mod surface_ranges; // (SU1) the surface validator: drawn pavement albedos against measured classes
pub mod cc0; // the CC0 scanned sets
pub mod virtual_texture;
pub mod city_bins; // (`--city-bins`)
pub mod hex_skip; // (`--hex-weight-skip`)
pub mod city_clusters; // (`--city-clusters`)
pub mod one_joint; // (`--one-joint-pattern`)
pub mod even_classes; // (`--probe-even-classes`)
pub mod class_turns; // (`--probe-class-turns`)
pub mod city_counts; // (`--city-counts`)
pub mod light_by_cause; // (`--light-by-cause`)
pub mod bounce_by_ray; // (`--bounce-by-ray`)
pub mod one_light_cache; // (`--one-light-cache`)
pub mod sky_visibility; // (`--one-light-cache` bit 128)
pub mod lamp_beams; // (`--car-lights`) the headlamps' beams from their lamp records
pub mod lamps_once; // (`--listed-lamps-once`)
pub mod true_sources_rooms; // (`--true-sources`, the rooms' share)
pub mod storey_lamps; // (`--lamps-stay-on-their-storey`)
pub mod surface_wear; // (`--deck-wear`, `--steel-plates`, `--station-wear`)
pub mod model_lods; // (`--model-lods`)
pub mod lens_detail; // (`--lens-detail`)
pub mod far_wear; // (`--far-roofs`, `--far-walls`)
pub mod surface_optics;
pub mod glass_runs; // (`--glass-by-material`)
pub mod seamless_detail; // (`--seamless-detail`) no light grid where the close-range grain repeats
pub mod fence_boards; // (`--fence-boards-vary`) a wooden fence's boards and joints differ as in photographs
pub mod plain_stucco; // (`--plain-stucco`) a stucco coat without a groove at every storey
pub mod thin_edges; // (`--thin-edges-keep-light`) no open sky on a surface one pixel wide
pub mod probe_handover; // (`--probe-handover`) no step between the scene probe and the sky at roughness 0.5
pub mod own_detail; // (`--own-detail`) no made-up detail over a material's own normal map
pub mod one_exposure_meter; // (`--one-exposure-meter`) no sky estimate under the camera's own meter
pub mod trim_on_masonry; // (`--trim-on-masonry`) no stone trim on painted stucco
pub mod foot_dirt; // (`--one-foot-dirt`) one film of dirt at a wall's foot, on the pavement's own line
pub mod sill_runs; // (`--runs-from-sills`) no run-off where nothing sheds water
pub mod indoor_finish; // (`--indoor-finish`) no weather or street dirt in a room
pub mod lens_streaks; // (`--lens-streaks`) the anamorphic lens's long line through each lamp
pub mod frontage_walk_tone; // (`--frontage-walk-tone`) one concrete from the kerb to the house
pub mod lamp_kinds; // (`--lamp-kinds`)
pub mod natural_sky; // (`--natural-twilight`, `--fog-billows`) the low sun's sky and the marine layer's top
pub mod edge_history; // (`--edge-history`) silhouettes keep their history under a moving camera
pub mod history_sharp; // (`--history-sharp`) sharp while the camera moves and after it stops
pub mod lamp_air; // (`--true-lamp-air`) the lamps light the air that is there
pub mod cloud_form; // (`--cloud-form`) unequal cloud lobes, soft rims, night clouds
pub mod fog_sea; // (`--fog-sea`) a fog layer seen from above as a sea of billows
pub mod lamp_maps_rest; // (`--idle-lamp-maps-rest`)
pub mod sealed_rooms; // (`--sealed-rooms`)
pub mod quiet_probe_faces; // (`--quiet-probe-faces`)
pub mod far_shade_by_ray; // (`--far-shade-by-ray`)
pub mod rays_leave_stand_ins; // (`--rays-leave-stand-ins`)
#[path = "lumen/probe_rest.rs"]
pub mod probe_rest; // (`--probe-share-rest`)
pub mod receivers_first; // (`--receivers-first`)
pub mod city_solid; // (`--city-depth-first`)
pub mod rest_order; // (`--rest-far-last`)
pub mod prop_kinds; // (measuring only) one kind of plant left out of the picture or of the shadow maps
pub mod cc0_decals; // street wear decals
pub mod devlog; // unified runtime DevLogs mode (`--devlogs` / `EO_DEVLOGS` / F2 Logs)
pub mod drs; // (`--dynamic-res`) zero-allocation closed-loop dynamic resolution controller
pub mod facade; // facade
pub mod far_box; // the far box's facade
pub mod far_shadow; // the far sun shadow hook (lighting)
mod probe_seal; // (`--true-sources`) probe reads with no floor
pub mod agx;
pub mod temporal_stability;
pub mod sun_rule; // (`--sun-footprint`, `--sun-one-answer`)
pub mod far_sun_shade; // (`--far-sun-shade`) hills' and buildings' shade past the cascades
pub mod far_city; // the far layer's fallback draw path and the built city's switches
pub mod ground2; // the open ground from the measured ground-green table
pub mod groundcover; // the ground vegetation and hill rock (hooks beside the props')
pub mod ground_contact; // (`--ground-contact-blend`, opt-in) the scanned rock's foot blended into its soil or lawn
pub mod lawn_blades; // GPU-driven near-field 3D manicured lawn grass blades
pub mod hitch; // hitch
pub mod hlod; // hlod
pub mod hlod_bake; // hlod
pub mod hlod_district; // hlod
pub mod hlod_lights;
mod surface_age; // the CPU sums of `--paint-weather` and `--stucco-age`
pub mod light_list; // the frame light list's two keeping rules, mirrored for tests
pub mod true_sources; // (`--true-sources`) nothing glows by itself; the `lights_out` test
pub mod far_shore_lights; // (`--far-shore-lights`) lamps on the far land // hlod
pub mod people_surface; // (`--people-surface`) cloth that reflects as cloth, wet in rain
pub mod animal_coats; // (`--animal-coats`) matte fur and feathers
pub mod plate_blur; // (`--plate-blur`) no plate reads
#[cfg(test)]
mod street_sources_tests;
mod street_retro;
mod head_lamp; // (`--true-sources`) the low beam as the rule shapes it // (`--true-sources`) signs, plates and lane paint send a lamp's light back to it // (`--true-sources`) the street's and the cars' own light
pub mod carried_history; // (`--carried-history`) what moves with the camera keeps its history
pub mod far_cars; // (`--far-car-lights`) the far city's moving car lamps
pub mod far_traffic; // the lanes `far_cars` draws, from the world's roads
mod cove_canopy;
pub mod impostor_bake; // (`--tree-impostors`) the distant trees' octahedral impostors' bake
pub mod photoreal_trees; // (`--photoreal-impostors`) the Photoreal Trees add-on's species as stored impostors
pub mod tree_impostors; // (`--tree-impostors`) their draw
mod park_aerial;
pub mod park_pbr4k;
pub mod park_tree_mesh;
pub mod hlod_trees; // hlod
pub mod kit;
pub mod kit_weld; // (`--weld-kit-vertices`)
pub mod shopfront_door; // (`--enterable-houses`) a shop's street door
pub mod enterable; // (`--enterable-houses`) a kit house's door and walk-in shell
pub mod enterable_plans; // (`--house-plans`) a walk-in house's rooms from a floor-plan template
#[cfg(test)]
mod house_leak_tests;
pub mod landmarks; // landmarks
pub mod deck_rooms; // the landmark decks' rooms: the camera meter's room and the player on a deck (look uniform)
pub mod light_shadow; // the lamp and headlight shadow hook (lighting)
pub mod lighting; // the lighting additions' timestamp set and slots
mod pass_stamps; // timestamp pairs for the passes without a slot (`gpu_frame_detail`)
#[cfg(all(test, target_vendor = "apple"))]
mod lazy_command_buffers;
#[cfg(all(test, target_vendor = "apple"))]
mod kept_residency_tests;
#[cfg(test)]
mod night_hold_tests; // (`--night-exposure`) no night frame burns
#[cfg(all(test, unix))]
mod finish_cost;
pub mod car_fx; // skid marks, smoke, dust, sparks and glass round a driven car
pub mod lab_smoke;
pub mod lit_fog; // the lit fog hook (lighting)
pub mod lumen_haze; // (`--lumen-haze`) street haze lit by the traced light, in the lit fog
pub mod look;
#[cfg(test)]
mod agents_swap_test;
#[cfg(test)]
mod metal_energy_tests;
#[cfg(test)]
mod wgsl_cpu; // a function of an assembled shader, run on the CPU
#[cfg(test)]
mod props_leaf_relief_tests;
#[cfg(test)]
mod car_material_tests; // (CM1) the cars' material harness: paint furnace, glints, lamp chromaticity
pub mod car_records; // (CM2) the car shader's look constants from the car records (eo-agents data/car-finishes.json)
pub mod materials_live; // material records edited while the game runs, on the agents' buffer
pub mod car_wear; // (`--car-wear`, CM8) the fleet bodies' baked masks in the car shader
pub mod car_age; // (`--car-wear`, CM3) each car's age and dirt in the car shader
pub mod car_lamp_master; // (CM6, `--car-lamp-master`) the cars' lamps from their records (eo-agents data/car-lamps.json)
mod own_switch; // (tests) a switch a test sets for its own thread
pub mod car_wheel_master; // (CM7, `--car-wheel-master`) the wheels from their records and the tyres' maps
pub mod car_decals; // (`--car-decals`, CM9) the cars' stickers and liveries in the car shader
pub mod car_surfaces; // (`--car-surfaces`) the interior's and trim's grain, one texture array
pub mod car_windscreen; // (`--car-windscreen`) dust, glare, the dash's reflection, rain and wipers
#[cfg(test)]
mod shade_tone_tests;
#[cfg(test)]
mod rt_head_tests;
#[cfg(test)]
mod cache_precision_test;
#[cfg(test)]
mod shadow_grain_test;
#[cfg(test)]
mod cache_visibility_test;
#[cfg(test)]
mod night_sky_test;
#[cfg(test)]
mod patina_response_tests;
pub mod occlusion; // occlusion
pub mod pace;
pub mod split_finish; // (`--split-finish`, opt-in) a frame's command buffers finished on worker threads
pub mod people_hero; // (`--npc-hero`) the near-field hero people: skin, subsurface, eyes, hair, morphs, live poses
pub mod people_hero_probe; // (`--npc-hero`) the hero's local street reflection and SH9 bounce probe
pub mod people_strands; // (`--strand-hair`) the digital humans' strand hair and its deep opacity map
pub mod photo; // the photographic finish's post pass (`--photo-finish`, stage W4)
pub mod photo_mode; // photo mode: depth of field and its finish
pub mod cine_post; // the cinematic look's post pass (`--look cinematic`, stage L1)
pub mod anamorphic; // (`--anamorphic-lens`) cylindrical-element anamorphic lens optics (post-TAA, pre-tonemap)
pub mod adapt_glare; // (`--adapt-glare`) transient dark-to-light eye-adaptation glare (post-TAA, pre-tonemap)
pub mod optics_pbr; // (`--optics-pbr`) roughness-first PBR, reflection purity, contact grounding & 4K micro-detail
pub mod pbr_pipeline; // (Priorities 2-8) unified BRDF, scan colour, hex-tiling, detail layer, age model, streaming, relief, decals, culling & trim sheets
pub mod age_model; // (`--age-model`, Priority 4) unified physical weathering, curvature edge-wear & height-based 3-layer blend
pub mod far_surface; // (`--far-surface`, Priority 5) per-tile baked far-surface ground/street cache ("RVT-lite")
pub mod mesh_decals; // (`--decals-by-cause`, Priority 6) reversed-Z depth-biased Mesh Decal pass
pub mod tyre_fx; // (`--car-tyre-fx`) tyre marks, smoke and dust
pub mod trim_sheet; // (`--trim-sheets`, Priority 8) shared 4K architectural trim sheet shader
pub mod dof; // subtle real-time gameplay depth of field (`--dof`, Pillar 5)
pub mod motion_blur; // per-pixel camera & object motion blur (`--motion-blur`, Pillar 5)
pub mod wheel_blur; // turning wheels smear along their own path in that blur (`--wheel-blur`)
pub use look::cmaa2; // pure-WGSL compute CMAA2 spatial anti-aliasing (`--cmaa2`)
pub mod metalfx; // native Apple MetalFX Temporal Scaler (`--metalfx`)
pub mod props; // props
pub mod props_lib; // props
pub mod props_lib2;
pub mod props_leaf_vein; // (`--leaf-venation`, opt-in) the leaves' venation programs by their rows' leaf types
pub mod crown_form; // (`--crown-form`) lit and shaded leaf masses in a crown
pub mod scattered_undersides; // (`--scattered-undersides`) rusty leaf faces here and there
pub mod park_soil_tone; // (`--park-soil-tone`) no brick-red park earth
pub mod crown_rim; // (`--crown-rim`) crowns open at their edges
pub mod leaf_size; // (`--leaf-size`) leaves at a leaf's size close up
pub mod leaf_glow; // (`--leaf-glow`) leaves lit through against the sun
pub mod lawn_patches; // (`--lawn-patches`) stripes, clover, dry and worn patches
pub mod lamp_leaves; // (`--lamp-leaves`) a crown under a lamp: its own shade, a leaf's colour
pub mod twig_groups; // (`--twig-groups`) near leaf cards carried on twigs
pub mod wild_slopes; // (`--wild-slopes`) wild hills seen from far off
pub mod tree_individual; // (`--tree-individual`) no two street trees alike
pub mod crown_shade; // (`--crown-shade`) a backlit crown dark inside, its limbs in shade
pub mod bluff_relief; // (`--bluff-relief`) gullies and bushes with shadows on wild slopes
#[cfg(test)]
mod true_leaves_tests; // (`--true-sources`) no leaf returns more than it gets
pub mod crown_gaps; // (`--crown-gaps`) sky through a crown of clumped leaves
pub mod props_leaf_glint;
pub mod props_yards; // the rear-yard fence's model (`--yard-detail`)
pub mod props_page_cull; // (`--posed-page-cull`) the sun pages' own prop lists
pub mod shadow_local; // (`--local-shadow-updates`) a write drops only the sun pages it can change
pub mod ray_guards; // (`--mirror-shell-late`, `--leaf-query-cards-only`) rays not worth tracing
pub mod drawn_ground; // (`--drawn-ground-plane`) the ground here from the drawn street
pub mod reflect_read_only; // (`--reflect-read-only`) no reflection ray the composite never reads
pub mod room_bounce_mean; // (`--room-bounce-mean`) a room's hit cells average more bounce rays
pub mod gi_contact;
pub mod room_contact_shade; // (`--room-contact-shade`) small things in rooms shade the floor they stand on
pub mod coat_ledger; // (`--coat-ledger`) the glaze and sheen of things in rooms keep the traced light
pub mod ray_turf; // (`--ray-turf-tone`) the rays see a lawn in the colour it is drawn
pub mod room_air; // (`--room-air`) no outdoor air between the eye and its room's walls
pub mod room_shared_weights; // (`--room-shared-weights`) the gather weighs a shared probe cell as it was shared
pub mod room_window_rays; // (`--room-window-rays`) a room's probes send a ray at its windows
pub mod thin_cloth; // (`--thin-cloth-light`) a curtain lets part of the light behind it through
pub mod bulb_light; // (`--bulb-light`) a plan's lamp gives its candela, all round
pub mod room_light_frames; // (`--room-light-frames`) surfaces in rooms average the probes' light over more frames
pub mod room_edge_light; // (`--room-edge-light`) a room's thin things and edges take traced light too
pub mod room_base; // (`--interior-light`) one light for every interior, made one way
pub mod ray_true_albedo; // (`--ray-true-albedo`) a ray's street hit has the drawn albedo
pub mod room_sun_patch; // (`--room-sun-patch`) a room's hit cells look for the sun's patch
pub mod room_cell_memory; // (`--room-cell-memory`) a room's hit cells hold more samples, sooner
pub mod room_cell_blend; // (`--room-cell-blend`) a room's hit cells are small and read blended
pub mod room_lamp_body; // (`--room-lamp-body`) a room lamp's own face is dark to gathering rays
pub mod room_lamp_limit; // (`--room-lamp-limit`) a gathering ray's one hit on a lamp in a room has a ceiling
pub mod room_smooth; // (`--room-smooth`) a wall in a room gets one smooth light
pub mod rooms_traced_light; // (`--rooms-by-traced-light`) a room's light is what the rays bring, with no fixed light added
pub mod rooms_reflect_rooms; // (`--rooms-reflect-rooms`) a rough face in a room with no probe slot reflects the room
pub mod veg_family; // the vegetation families: every props render model's family, or not a plant (VEGETATION-PLAN V0)
pub mod yards; // the rear yards' ground classes in the terrain's shader (`--yard-detail`)
pub mod probe; // facade
pub mod probe_grid; // the reflection probes on the streets round the camera (lighting)
pub mod front_daylight; // the playable house's measured garden daylight (`--house-front-daylight`)
pub mod fittings; // (`--front-fittings`) library items in the box parts' place in the near kit packs
pub mod front_fit; // (`--fit-front-to-slope`) foot steps and level garage aprons where the walk slopes along a front
pub mod front_yard; // (`--front-yards`) the houses' front yards dressed: driveways, entry paths, beds, lawns
pub mod ground_level; // (`--ground-level`) houses that meet their street: the planned fronts the yards are drawn from
pub mod low_frontage; // (`--low-frontage-floor`) a building on two streets at different levels stands on the lower one it opens onto
pub mod wall_settings; // `wall/weather` set in the running game, by building, place or world
pub mod window_optics; // the playable house's traced window optics (`--house-window-optics`)
pub mod glass_types;
pub mod glass_settings; // `window/glass` set in the running game, by building, place or world
pub mod rooms;
pub mod window_openings; // (`--open-windows`, `--insect-screens`) windows that stand open, and their insect screens
pub mod reflected_city; // (`--reflected-city`) the far city in a reflection
pub mod pane_mirror; // (`--pane-ray-on-line`, `--pane-leaves`) what a see-through pane mirrors
pub mod facade_sun; // (`--facade-sun`) sunlight thrown by glass facades
pub mod tower_glass; // (`--tower-glass`) a tower's glass in its facade's own storeys and panes
pub mod scene_light; // (`--scene-light-capture`, CA0) the scene's linear light beside each capture
pub mod indoor_meter; // (`--indoor-meter`) one camera meter for every interior
pub mod window_view; // (`--window-view`) the street through a window, seen from a room by day
pub mod window_joinery; // (`--window-joinery`) the frame round a pane, filtered to the pixel
#[cfg(test)]
mod window_suite_tests; // every window switch at once
pub mod mirrored_windows; // (`--mirrored-windows`) a window mirrored in a window has its frame, its blind and its room
pub mod whole_panes; // (`--whole-panes`) a window's glass is one smooth sheet, with no joint where no bar stands
pub mod pane_weather; // (`--pane-weather`) rain on window glass, and condensation inside it
pub mod room_glass; // (`--room-glass`) a clock's glass mirrors its room, not the sky
pub mod room_pixels; // (`--room-pixels`) rooms behind glass filtered for this frame's pixels
pub mod lamp_glow; // (`--no-lamp-glow`) a lamp's face at night and in mirrors
pub mod indoor_white; // (`--indoor-white`) the camera's white in a room
pub mod window_lit; // (`--one-window-rule`) the one lit-window rule, mirrored for the CPU
pub mod building_hours; // who is where and which lamps are on by the hour, from published schedules
pub mod window_habits; // (`--window-habits`) lamps, coverings and televisions as people keep them
pub mod furnished_rooms; // (`--furnished-rooms`) the lived-in rooms behind the windows
pub mod window_identity; // (both) one window is one window at every distance
pub mod one_camera; // (`--one-camera`, CA1) one metered camera with a plain response
pub mod one_lawn; // (`--one-lawn`) the clump lawn and its ground as one canopy
pub mod sensor_noise; // (`--sensor-noise`, CA1/CA2) the one camera's sensor noise in place of the display grain
pub mod camera_colour; // (`--camera-colour`, CA1/CA7) the camera's colour rendering, fitted to the colour match
pub mod camera_curve; // (`--camera-curve`, CA7) one display tone curve on the lightness, fitted to the colour match
pub mod hyper_tonemap; // (`--hyper-tonemap`) unified global physical exposure, sensitometric AgX & neutral-safe Oklab color
pub mod hybrid_rooms; // (`--hybrid-rooms`) Stage 2 Tier A real instanced 3D interior rooms
pub mod light_env; // (`EO_LIGHT_*`, `EO_FLOOR_*`, `EO_SURFACE_*`, `EO_EXPOSURE_EV`) global lighting, bounce & surface env controls
pub mod light_balance; // (`--light-balance`) indirect light of the right amount and kind
pub mod canopy; // (`--light-balance`) the trees' crowns over the ground, for the occlusion pass
pub mod cluster_draw;
pub mod light_samples;
pub mod cluster_geometry;
pub mod rigid_vegetation;
pub mod radiance_cache; // cascaded world-space multi-bounce DDGI radiance cache (`--radiance-cache`)
pub mod restir_di; // ReSTIR DI / MegaLights-style stochastic many-light shadowing (`--restir-di`)
pub mod rt_composite; // the ray-traced passes' G-buffer and deferred composite (`--rt-gi`, `--rt-reflect`, `--rt-shadows`)
pub mod rt_dynamic_lights; // dynamic moving-vehicle headlights & taillights for RTGI/DDGI (`--rt-dynamic-lights`)
pub mod rt_gi; // ray-traced one-bounce diffuse light (`--rt-gi`)
pub mod rt_near; // distance-only traced queries (`--traced-near-hits`)
pub mod rt_waves; // tracing and hit shading in separate kernels (`--ray-waves`)
pub mod rt_path_trace; // opt-in multi-bounce path tracer (`--path-trace` / `--realtime-pt`)
pub mod rt_reflect; // ray-traced reflections (`--rt-reflect`)
pub mod rt_restir_di; // NVIDIA ReSTIR DI direct local-light resampling (`--restir-di` / `--realtime-pt`)
pub mod rt_leaf; // (`--rt-shadows`) every drawn crown's alpha-tested leaf cards for the traced sun shadow
#[cfg(all(test, target_os = "macos"))]
mod rt_actor_tests;
pub mod rt_scene; // the traced scene every ray-traced pass shares (`--rt-gi`, `--rt-reflect`, `--rt-shadows`)
pub mod rt_shadow; // primary hardware ray-traced sun shadows (`--rt-shadows`)
pub mod rt_sharc; // NVIDIA SHaRC world-space Spatial Hash Radiance Cache (`--sharc` / `--realtime-pt`)
pub mod shade_fix; // (`--shade-fix`) the traced sun shadow only darkens; every drawn park crown traced
pub mod rt_match; // (`--rt-scene-match`) the traced scene holds what the raster draws: the drawn kit rung, posed people
pub mod rt_contact; // ray-traced contact grounding: near-field occlusion (`--rt-contact`)
pub mod light_field; // (`--light-field`) the radiance cache fed into the occlusion target for the forward passes
pub mod garage_lights;
pub mod garage_ceiling;
pub mod garage_stalls;
pub mod garage_clutter;
pub mod shop_lights; // lit shop windows at night (`--shop-light`, stage N1)
pub mod shop_light_cache; // the shop lights' placement on disk (`<cache>/shop-lights/`, `--no-shop-light-cache`)
pub mod sign_letters; // the shop signs' words (`--facade-clutter`, stage S1)
pub mod aerial_ground; // the open ground's colour from the aerial survey (`--no-aerial-ground`, Docs/HILLS-PLAN.md H2)
pub mod sky; // sky
pub mod station; // (`--subway-art`) the station's CC0 textures under its baked light (draw.wgsl `st_textured`)
pub mod escalators;
pub mod lift_car; // (`--subway`) the running escalators' steps along their belts (draw.wgsl `esc_move`)
pub mod skyline_field; // citywide 2.5D skyline heightfield + horizon sky-vis / bent normal / distant sun shadows
mod sky_reflect; // (`--screen-reflect`) the histories' mip chain (the reflect track)
pub mod smooth_time; // the drawn hour following the clock (`--smooth-time`)
pub mod still_water; // (`--still-water`) ponds and lagoons reflect as still water
pub mod lit_rain; // (`--lit-rain`) rain lit by the lamps and headlamps beside it
#[cfg(test)]
mod water_pose_tests;
pub mod water_columns; // (`--long-reflections`) the columns' lamps by wedge about the eye
pub mod true_streaks; // (`--true-wet-streaks`) the lamps' streaks on a wet road
pub mod long_reflections; // (`--long-reflections`) every lamp over water throws its column
pub mod rain_beads; // (`--rain-beads`) drops on wet car paint
pub mod street;
pub mod street_render; // the street render fixes' kill switches (`--no-rt-near-streets`, `--no-street-asphalt-4k`, ...)
pub mod structures; // grade-separated roads (`--structures`)
pub mod scene;
pub mod surfaces;
pub mod transport;
#[cfg(test)]
mod transport_surface_tests;
#[cfg(test)]
mod transport_atmo_tests;
pub mod upload;
pub mod view_detail;
pub mod weathering; // surface weathering that reads (`--grime`, stage W1)
pub mod street_life; // litter, graffiti, posters (`--street-life`, stage W2b)
pub mod street_pbr; // the street's physically based surface (`--street-pbr`)
pub mod kerb_cuts; // (`--street-dress`) the kit's garage doors the street cuts its kerbs at
pub mod seabed;
pub mod ocean_life;
pub mod draw_ranges; // the fixed-slot lists drawn in conservative ranges
pub mod water; // water
pub mod water_line; // (`--water-line`) the lens crossing the surface
pub mod bay_water; // (`--wave-reflections`, `--bay-colour`, `--sea-patches`)
pub mod liquid; // unified camera-local 2D liquid shallow-water solver & phase memory
pub mod surf; // the surf strip along the beaches
pub mod farshore; // the far terrain
pub mod planet;
pub mod perf_log; // structured, tagged performance debugging logs (`--perf-log` / `EO_PERF_LOG`)
pub mod slow_spots; // where the game is slow (`--slow-spots`)
pub mod pipeline_threads; // start-up: the renderer's pipelines built on worker threads (`--no-pipeline-threads`)

use anyhow::{Context, Result, anyhow};
use authored::{GpuLodGroup, GpuMaterial};
use bytemuck::{Pod, Zeroable};
use camera::{Camera, frustum_planes};
use scene::{GpuObject, Scene, Vertex};
use cluster_geometry::shared::views::source::Capture as SourceCapture;
use wgpu::util::DeviceExt;

pub use wgpu;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const IDS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
/// All stochastic frame seeds repeat on this boundary in matched captures.
pub const CAPTURE_PHASE_PERIOD: u32 = 1 << 14;
/// Bytes of one `DrawIndexedIndirectArgs`.
pub const DRAW_ARGS_BYTES: u64 = 20;
/// Timestamp queries written per frame: cull begin/end, city pass begin/end
/// (the early pass with occlusion on), then (look.rs) shadow cull begin/end,
/// shadow depth begin/end, post begin/end, (surfaces) AO begin/end, then
/// (occlusion) pyramid + late cull begin/end and late city pass begin/end.
/// Post is the last pass executed whatever its slot.
pub const QUERIES_PER_FRAME: u32 = 42; // +2 (Q_LIQUID_SIM, slots 40-41) // +2 (Q_WIRE_OVERLAY, slots 38-39) // +4 (Q_WATER_PPR, Q_SCENE_METER, slots 34-37) // +2 (sky::Q_CLOUD_SHADOW, slots 32-33) // +10 (sky::Q_SKY_*, slots 22-31) // water: +4 (Q_WATER_FFT, Q_WATER) // facade: +2 for the scene probe (Q_PROBE) // surfaces: +2 for the AO pass (look::Q_AO); +4
/// timestamp slots of the pyramid + late cull pass and the late city pass.
pub const Q_OCCLUSION: u32 = 12;
pub const Q_LATE_DRAW: u32 = 14;
/// the scene probe's face (cull + draw, and on a capture's last face the fill and levels).
pub const Q_PROBE: u32 = 16;
/// the FFT (+ the patch cull without occlusion), and the water pass
/// with the glass drawn after the water in it (the frame copy is the gap between the two).
pub const Q_WATER_FFT: u32 = 18;
pub const Q_WATER: u32 = 20;
/// the water's projected-reflection pass (inside the gap between the FFT and the water pass).
pub const Q_WATER_PPR: u32 = 34;
/// the scene meter's histogram pass (before post).
pub const Q_SCENE_METER: u32 = 36;
/// the bridges' wire overlay over the resolved frame (after the sky's bloom,
/// before the scene meter and post). Untimed, its GPU time landed in the
/// serial share of the next timed pass, the scene meter's (post's without it).
pub const Q_WIRE_OVERLAY: u32 = 38;
/// the unified dual-cascade 2D liquid SWE + micro-ripple compute pass (before the city pass).
pub const Q_LIQUID_SIM: u32 = 40;
/// Counter words (see cull.wgsl): opaque draws, blend draws, triangles, model
/// parts drawn, model triangles, footprint stand-ins drawn, kit objects, kit
/// triangles, street objects, street triangles, (occlusion) late opaque draws,
/// objects in the frustum, triangles in the frustum, objects drawn early,
/// objects found occluded, grade-separated road triangles, then the bounded
/// draws' guards (bounds.rs, `--bounded-draws` only): opaque and transparent
/// objects in the widened frustum, then within the ring.
pub const COUNTER_WORDS: usize = 32; // was 26 (+ the city classes' eight lists, `CityClasses`: street, landmark, special, glass; + the general and street classes' near lists, `VolumeClasses`)
/// The first count word of the city's class lists (`CityClasses`): the
/// street's early and late draws, then the landmarks', special, and opaque glass (cull.wgsl `class_word`).
pub const CLASS_WORD: u32 = 20;
/// The first count word of the general and street classes' objects an interior volume can
/// reach (`VolumeClasses`, cull.wgsl classes 5 and 6): general early, late, street early, late.
pub const NEAR_WORD: u32 = CLASS_WORD + 8;
/// How far past an object's bounds a vertex shader may move it (cull.wgsl `near_volume`).
const VOLUME_MARGIN_M: f32 = 2.0;

/// Whether opaque glass splits into its own `CITY_GLASS` pipeline so `CITY_GENERAL`
/// walls, roofs and terrain compile out 5,000+ lines of interior room raymarching and
/// glass optics. Active only when `CityClasses` is on, `CityGlass` is not switched off,
/// `--facade-test` is off, and at least one glass/room shading feature is compiled in
/// (false on default `--quality medium`).
pub fn city_glass_active() -> bool {
    if !CityClasses::wanted() || !CityGlass::wanted() || kit::FACADE_TEST.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        return false;
    }
    let f = look::shader_features();
    f.room_depth || f.office_floors || f.lit_rooms || f.shop_light || f.window_sunlight || f.facade_glass
}

/// (`--no-city-glass`) The opaque glass class (`CITY_GLASS`): off, opaque glass
/// draws in `CITY_GENERAL` as before the class, and every kit building is one
/// object per rung again (no `kit::GLASS_PART_MARK` parts).
pub struct CityGlass;

impl CityGlass {
    /// The switch that keeps opaque glass in the general class (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-city-glass";

    /// Whether opaque glass may take its own class (unless `--no-city-glass`).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH))
    }
}

/// The city's opaque pass split by class. One fragment shader for every
/// opaque object holds every surface's code (the street surface, the
/// landmarks' surface kinds, the rest), and Apple's GPU pays for the whole
/// shader on every pixel: compiled out on its own, the landmarks' code took
/// the early draw from 5.2 to 3.1 ms (min over 720 frames, city_overview) and
/// the street surface's to 3.0. With the compacted lists the cull sorts each
/// opaque object by its material (cull.wgsl `city_class`) into one of three
/// list pairs (early, late), each drawn with a pipeline that compiles only
/// its class's surface (look.rs `city_shader_source_class`); every object
/// takes the code it took in the one shader. `--no-city-classes` keeps the
/// one pipeline and list as before; the glass, the probe, the fixed-slot
/// lists, the bounded draws and the traced passes keep it too.
pub struct CityClasses;

thread_local! {
    static CITY_CLASSES_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl CityClasses {
    /// The switch that keeps the one pipeline (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-city-classes";

    /// Whether a renderer made now splits the classes (unless
    /// `--no-city-classes`, or a `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        CITY_CLASSES_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with renderers made meanwhile on this thread splitting the
    /// classes or not (tests: the two side by side in one process).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = CITY_CLASSES_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CITY_CLASSES_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }

    /// cull.wgsl's class constants (the material flags as draw.wgsl reads them).
    fn cull_wgsl() -> String {
        let house_mask = authored::F_FRONT_DAYLIGHT | authored::F_JOINERY_LIGHT | authored::F_STOOP_LIGHT | authored::F_HOUSE_SPECIAL;
        format!(
            "\n// generated by lib.rs CityClasses\nconst CC_COUNTER_WORDS: u32 = {COUNTER_WORDS}u;\nconst CC_KIT_GLASS_PART: u32 = {}u;\nconst CC_F_STREET: u32 = {}u;\nconst CC_F_GLASS: u32 = {}u;\nconst CC_LM_SURFACE_SHIFT: u32 = {}u;\nconst CC_LM_SURFACE_HIGH_SHIFT: u32 = {}u;\nconst CC_F_HOUSE_MASK: u32 = {house_mask}u;\nconst CC_CLASS_WORD: u32 = {CLASS_WORD}u;\nconst CC_LOOK_VEC4S: u32 = {}u;\nconst CC_LOOK_LX20: u32 = {}u;\nconst CC_VOLUME_MARGIN: f32 = {VOLUME_MARGIN_M:?};\n",
            kit::GLASS_PART_MARK,
            authored::F_STREET,
            authored::F_GLASS,
            landmarks::SURFACE_SHIFT,
            landmarks::SURFACE_HIGH_SHIFT,
            look::LOOK_UNIFORM_BYTES / 16,
            look::LOOK_LX_OFFSET / 16 + 20
        )
    }
}
/// The general and street classes split by the interior volumes (`--interior-volumes`: the
/// stations' levels, the landmarks' covered rooms and decks). Every class shader evaluates the
/// active volumes for each pixel it shades, and Apple's GPU pays for that code on every wall,
/// roof and street in the city, which no volume reaches: compiled out of the city's shaders,
/// the draw pass took 4.38 ms to 3.53 on the street walk (`--play-look --quality hyper`, the
/// volumes off at run time). The cull tests each opaque general or street object's bounds
/// against the volumes the shader reads this frame (cull.wgsl `near_volume`) and puts the
/// objects a volume can reach in lists of their own, drawn with the class's pipeline as it
/// was; the rest of the class is drawn with a twin compiled without the volumes' code (look.rs
/// `volume_free`), which gives the light the volumes' code gives outside every volume: the
/// same pixels. `--no-volume-classes` keeps one pipeline a class.
pub struct VolumeClasses;

thread_local! {
    static VOLUME_CLASSES_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl VolumeClasses {
    /// The switch that keeps one pipeline a class (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-volume-classes";

    /// Whether a renderer made now splits the classes (unless `--no-volume-classes`, or a
    /// `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        VOLUME_CLASSES_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with renderers made meanwhile on this thread splitting the classes or not.
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = VOLUME_CLASSES_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                VOLUME_CLASSES_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// The count emulation's cut: a camera that moved this far, or turned past
/// this cosine (90 degrees), needs fresh conservative draw counts until the
/// asynchronous read-backs describe the new view.
pub const COUNT_CUT_M: f32 = 30.0;
pub const COUNT_CUT_COS: f32 = 0.0;

/// The rotation (radians) from camera `a`'s view to `b`'s: the larger of the
/// angles its forward and its right turned through (a turn about the view
/// axis moves the right, a look straight down turning its yaw).
pub fn view_turn(a: &Camera, b: &Camera) -> f32 {
    let angle = |u: glam::Vec3, v: glam::Vec3| u.cross(v).length().atan2(u.dot(v));
    angle(a.forward(), b.forward()).max(angle(a.right(), b.right()))
}

/// Whether two cameras project the same way (field of view, aspect, clip
/// planes, roll, optical centre): only their pose differs.
pub fn same_lens(a: &Camera, b: &Camera) -> bool {
    a.fov_y_deg == b.fov_y_deg && a.aspect == b.aspect && a.near == b.near && a.far == b.far && a.roll == b.roll && a.jitter == b.jitter
}

/// Keep an authored lens shift separate from the sample added for this frame.
pub(crate) struct FrameCameras<'a> {
    source: &'a Camera,
    sampled: Camera,
}

impl<'a> FrameCameras<'a> {
    fn new(source: &'a Camera, temporal: [f32; 2]) -> Self {
        let sampled = Camera {
            jitter: [source.jitter[0] + temporal[0], source.jitter[1] + temporal[1]],
            ..*source
        };
        Self { source, sampled }
    }
}

/// Terrain tiles further than this (camera to tile box) draw their coarse level.
pub const TERRAIN_LOD_DISTANCE_M: f32 = 1200.0;

#[derive(Clone, Copy, Debug)]
pub struct GpuOptions {
    /// wgpu's indirect-call validation (on by default in wgpu release builds).
    pub indirect_validation: bool,
    /// Ignore MULTI_DRAW_INDIRECT_COUNT even if the adapter has it.
    pub force_no_indirect_count: bool,
    /// Without MULTI_DRAW_INDIRECT_COUNT, keep the uncompacted per-slot
    /// fallback instead of the count emulation (`counted`) and the bounded
    /// draws (`--no-count-emulation`).
    pub force_no_count_emulation: bool,
    /// Without MULTI_DRAW_INDIRECT_COUNT and with the count emulation, bound
    /// the lists the culls count guards for (the city's, the sun cascades',
    /// the probe's, the far layer's and the distant trees') by those guards
    /// instead of the counts read back (bounds.rs; `--bounded-draws`, off by
    /// default; `--no-bounded-draws` wins). See `GpuContext::draw_lists`.
    pub bounded_draws: bool,
    pub backends: wgpu::Backends,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self { indirect_validation: true, force_no_indirect_count: false, force_no_count_emulation: false, bounded_draws: false, backends: wgpu::Backends::PRIMARY }
    }
}

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub adapter_features: wgpu::Features,
    pub enabled_features: wgpu::Features,
    pub indirect_count: bool,
    /// Without `indirect_count`: the lists are still compacted on the GPU and
    /// drawn to a bound read back from their counts (`counted`).
    pub count_emulation: bool,
    /// With `count_emulation` and `GpuOptions::bounded_draws`: the lists the
    /// culls count guards for are drawn to a bound from those guards instead
    /// (bounds.rs); the other emulated lists keep the read-back bound.
    pub bounded_draws: bool,
    pub timestamps: bool,
    pub first_instance: bool,
    pub options: GpuOptions,
    /// BC block compression (the CC0 sets are BC7 / BC5).
    pub bc: bool,
    /// Why an eligible non-Metal query preview reverted to ordinary lighting.
    pub query_preview_fallback: Option<&'static str>,
    /// Inline ray queries available to all eligible passes.
    pub ray_query: bool,
    /// Declared last so `device`/`queue` finish dropping before any shared GPU lease releases.
    _gpu_lease: Option<gpu_turn::SharedLease>,
}

impl GpuContext {
    /// Whether the draw lists are compacted on the GPU: with
    /// MULTI_DRAW_INDIRECT_COUNT, or through the count emulation without it.
    pub fn compaction(&self) -> bool {
        self.indirect_count || self.count_emulation
    }

    pub fn create_instance(opts: &GpuOptions) -> wgpu::Instance {
        let mut flags = wgpu::InstanceFlags::from_build_config();
        flags.set(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL, opts.indirect_validation);
        let flags = flags.with_env();
        let desc = wgpu::InstanceDescriptor { backends: rt_scene::query_device::backends(opts.backends), flags, ..wgpu::InstanceDescriptor::new_without_display_handle_from_env() };
        wgpu::Instance::new(desc)
    }

    pub fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>, options: GpuOptions) -> Result<Self> {
        let _gpu_lease = gpu_turn::on_open()?; // EO_GPU_GATE / EO_GPU_LOCK_FILE: wait for this process's turn on the GPU
        pipeline_threads::observe_builds(); // each pipeline's build under the `shader` perf tag
        icb_draws::device_made(); // (`--icb-draws`) before the first pipeline and sampler
        let select = || pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        }))
        .map_err(|e| anyhow!("no GPU adapter: {e}"));
        let mut adapter = select()?;
        let info = adapter.get_info();
        let adapter_features = adapter.features();
        let down = adapter.get_downlevel_capabilities();
        if !down.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION) {
            return Err(anyhow!("adapter {} lacks DownlevelFlags::INDIRECT_EXECUTION; indirect draws impossible", info.name));
        }
        if !down.flags.contains(wgpu::DownlevelFlags::VERTEX_STORAGE) {
            return Err(anyhow!("adapter {} lacks DownlevelFlags::VERTEX_STORAGE; the vertex shader reads the object table", info.name));
        }
        let mut wanted = wgpu::Features::empty();
        let indirect_count =
            adapter_features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT) && !options.force_no_indirect_count;
        if indirect_count {
            wanted |= wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        }
        // The adapter decides the indirect count; without it the lists are
        // compacted and drawn to a CPU bound (the count emulation, its
        // guarded lists by the guards with `bounded_draws`) unless
        // `--no-count-emulation` keeps the fixed-slot lists (`draw_lists`).
        let count_emulation = !indirect_count && !options.force_no_count_emulation;
        let bounded_draws = count_emulation && options.bounded_draws;
        let timestamps = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if timestamps {
            wanted |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // Every indirect command carries its object index as first_instance:
        // that is how a vertex finds its object (material, stress copy).
        let first_instance = adapter_features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        if !first_instance {
            return Err(anyhow!(
                "adapter {} lacks Features::INDIRECT_FIRST_INSTANCE, which this renderer uses to pass the object index to the shaders (no fallback is implemented: it would need a per-vertex object id)",
                info.name
            ));
        }
        wanted |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
        // the people atlases are BC; without the feature they are decoded to RGBA8.
        // the far layer's facade pages are BC3 with it too (RGBA8 otherwise).
        // the CC0 sets are uploaded block-compressed when the adapter samples BC.
        let bc = adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        virtual_texture::set_supported(bc && down.flags.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE));
        if bc {
            wanted |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }
        tree_impostors::set_supported(bc); // (`--tree-impostors`: BC7 layers)
        // (lighting) the lamp and headlight shadow maps' casters clip each triangle to its
        // atlas tile with it (light_shadow.rs; without it they discard the fragments outside).
        if adapter_features.contains(wgpu::Features::CLIP_DISTANCES) {
            wanted |= wgpu::Features::CLIP_DISTANCES;
        }
        // (`--strand-spread`) wgpu lets a pass draw into several layers only with it.
        wanted |= adapter_features & wgpu::Features::MULTIVIEW;
        // (`--car-wear`, car_wear.rs) a car's baked masks are found per triangle corner: the
        // triangle's index in its draw and the fragment's barycentrics. Without both the
        // switch stays off and the cars draw as before.
        wanted |= adapter_features & crate::car_wear::FEATURES;
        // Native Nanite hardware visibility uses a single unsigned maximum
        // where supported. Other adapters can use ordered 32-bit passes.
        if adapter_features.contains(cluster_draw::raster::ATOMIC64)
            && down.flags.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
        {
            wanted |= cluster_draw::raster::ATOMIC64;
        }
        crate::car_wear::set_supported(adapter_features.contains(crate::car_wear::FEATURES));
        let ordinary = wanted;
        let mut ray_query = rt_scene::query_device::eligible(
            info.backend, info.device_type, adapter_features, rt_scene::wanted(), rt_scene::query_device::preview(),
        );
        let limits = adapter.limits();
        let mut query_preview_fallback = None;
        if ray_query && matches!(info.backend, wgpu::Backend::Dx12 | wgpu::Backend::Vulkan) {
            query_preview_fallback = rt_scene::query_device::scene_limit(&limits);
            if let Some(reason) = query_preview_fallback {
                eprintln!("gpu: native query preview unavailable on {:?}: {reason}", info.backend);
                ray_query = false;
            }
        }
        if ray_query {
            wanted |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
            if (rt_scene::lumen_evidence::enabled() || rt_reflect::lumen_reflections_enabled()
                || rt_gi::process_args().iter().any(|s| matches!(s.as_str(), "--lumen" | "--lumen-reflections")))
                && (look::shader_features().glass_reproject || rt_reflect::glass_reproject_from_args())
                && adapter.get_texture_format_features(wgpu::TextureFormat::R32Uint).allowed_usages.contains(wgpu::TextureUsages::STORAGE_ATOMIC)
            {
                wanted |= adapter_features & wgpu::Features::TEXTURE_ATOMIC;
            }
        }
        let open = |adapter: &wgpu::Adapter, features: wgpu::Features| {
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("eo-device"),
                required_features: features,
                required_limits: limits.clone(),
                // SAFETY: the only experimental feature here is explicitly
                // requested on an eligible adapter that advertises it.
                experimental_features: if features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                ..Default::default()
            }))
        };
        let (device, queue) = match open(&adapter, wanted) {
            Ok(pair) => pair,
            Err(err) if ray_query && matches!(info.backend, wgpu::Backend::Dx12 | wgpu::Backend::Vulkan) => {
                // An adapter handle can be used for one device request. Only
                // retry on a fresh handle for the same physical adapter.
                eprintln!("gpu: native query preview refused ({err}), retrying without queries");
                adapter = select()?;
                if adapter.get_info() != info || adapter.features() != adapter_features || adapter.limits() != limits {
                    return Err(anyhow!("GPU selection changed while recovering from query refusal: {err}"));
                }
                query_preview_fallback = Some("driver refused the preview device");
                ray_query = false;
                wanted = ordinary;
                open(&adapter, wanted).context("request_device without queries")?
            }
            Err(err) => return Err(err).context("request_device"),
        };
        virtual_texture::set_device_limits(&device.limits());
        let _ = props::SURVEY_LIMITS.set(device.limits());
        // wgpu reports a lost device only through this callback (its errors
        // after the loss are dropped, and submissions quietly do nothing), so
        // say it, with the driver's reason, instead of failing later on a wait.
        device.set_device_lost_callback(|reason, message| {
            devlog::error(devlog::Channel::Gpu, &format!("device lost ({reason:?}): {message}"));
            eprintln!("gpu: device lost ({reason:?}): {message}");
        });
        if devlog::enabled() {
            device.on_uncaptured_error(std::sync::Arc::new(|err| {
                devlog::error(devlog::Channel::Gpu, &format!("wgpu uncaptured error: {err}"));
                eprintln!("gpu: uncaptured error: {err}");
            }));
        }
        let ctx = Self {
            instance,
            adapter,
            device,
            queue,
            info,
            adapter_features,
            enabled_features: wanted,
            indirect_count,
            count_emulation,
            bounded_draws,
            timestamps,
            first_instance,
            options,
            bc, // cc0
            ray_query,
            query_preview_fallback,
            _gpu_lease,
        };
        if devlog::channel_on(devlog::Channel::Gpu) {
            devlog::info(
                devlog::Channel::Gpu,
                &format!(
                    "device ready adapter={:?} backend={:?} driver={:?} draw_lists={} timestamps={} bc={} ray_query={} max_tex2d={}",
                    ctx.info.name,
                    ctx.info.backend,
                    ctx.info.driver_info,
                    ctx.draw_lists(),
                    ctx.timestamps,
                    ctx.bc,
                    ctx.ray_query,
                    ctx.device.limits().max_texture_dimension_2d,
                ),
            );
        }
        Ok(ctx)
    }

    /// How the draw lists are drawn, in this precedence:
    ///
    /// 1. `indirect-count`: the adapter's MULTI_DRAW_INDIRECT_COUNT (unless
    ///    `--no-indirect-count`); the GPU reads each list's count.
    /// 2. `count-emulation` (Metal's default): compacted lists drawn to a
    ///    bound from their counts read back (`counted`), unless
    ///    `--no-count-emulation`.
    /// 3. `bounded` (`--bounded-draws`, which needs 2): as 2, but the lists
    ///    the culls count guards for are drawn to a bound from those guards
    ///    (bounds.rs); the other emulated lists (the far sun shadow map's)
    ///    keep 2's bound.
    /// 4. `slots`: one slot per object, issued in conservative block ranges
    ///    (`draw_ranges`, unless `--no-draw-ranges`), with the far layer's
    ///    own fixed-size lists (`far_fallback`).
    pub fn draw_lists(&self) -> &'static str {
        if self.indirect_count {
            "indirect-count"
        } else if self.bounded_draws {
            "bounded"
        } else if self.count_emulation {
            "count-emulation"
        } else {
            "slots"
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    planes: [[f32; 4]; 6],
    /// xyz camera, w terrain LOD distance.
    cam: [f32; 4],
    object_count: u32,
    compact: u32,
    group_count: u32,
    blend_base: u32,
    hlod_enter: f32,
    hlod_exit: f32,
    blend_first: u32,
    /// (`VolumeClasses`) 1: the general and street objects a volume can reach in their own lists.
    volume_classes: u32,
    /// Kit LOD radii: near enter, near exit, mid enter, mid exit (metres to the bounds).
    kit: [f32; 4],
    /// Street LOD radii: near enter, near exit, mid enter, mid exit (metres to the bounds).
    street: [f32; 4],
    /// the city pass's clip matrix.
    view_proj: [[f32; 4]; 4],
    /// x two-phase occlusion on, y late opaque list base (slots).
    occ: [u32; 4],
    /// the bounded lists' guards: the widened frustum's planes; x the ring's
    /// reach, y the near sphere, z 1 to count them (bounds.rs).
    wide: [[f32; 4]; 6],
    guard: [f32; 4],
    /// x the frame's reach (`lens_detail`).
    reach: [f32; 4],
}

/// The sun-shadow lists' key: what the cascades were fitted for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowKey {
    pub eye: glam::Vec3,
    pub to_sun: glam::Vec3,
    pub lens: [f32; 4],
    /// the camera's view (the wide guard holds for the turns its key covers).
    pub view: bounds::ViewKey,
    /// how far the eye may move before the ring guard is stale (look::LookGpu::set_guard_move).
    pub margin: f32,
}

impl ShadowKey {
    fn cover(&self, now: &ShadowKey) -> bounds::Cover {
        let same = self.lens == now.lens && self.to_sun.dot(now.to_sun) > 0.999_999;
        let near = self.eye.distance(now.eye) <= self.margin;
        if !same || !near || !self.view.guards_supported(&now.view) {
            bounds::Cover::None
        } else if self.view.cover(&now.view) == bounds::Cover::Wide {
            bounds::Cover::Wide
        } else {
            bounds::Cover::Ring
        }
    }
}

/// What one frame drew with the bounded lists (and what its read-back is checked against).
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameBounds {
    pub frame: u64,
    pub view: bounds::ViewKey,
    /// commands drawn: the opaque list (early with occlusion), the late opaque list, the glass.
    pub city: [u32; 3],
    pub occlusion: bool,
    /// the cascades refreshed (key, mask) and their bounds.
    pub shadow: Option<(ShadowKey, u32, [u32; 3])>,
    /// the probe face's capture point, face and bound.
    pub probe: Option<(glam::Vec3, u32, u32)>,
    /// the probe's count pass for a capture at this point (its faces wait for the counts).
    pub probe_count: Option<glam::Vec3>,
    pub trees: Option<u32>,
    pub hlod: Option<u32>,
}

enum UpdatePurpose { Draw, Stream, CullReadback }

/// Every bounded list's bound and the read-back ring they learn from.
struct DrawBounds {
    frame: u64,
    opaque: bounds::ListBound<bounds::ViewKey>,
    blend: bounds::ListBound<bounds::ViewKey>,
    shadow: [bounds::ListBound<ShadowKey>; 3],
    probe: bounds::ListBound<glam::Vec3>,
    /// the probe's per-face counts for a capture point, and the count pass asked for (point, frame).
    probe_faces: Option<(glam::Vec3, [u32; 6])>,
    probe_asked: Option<(glam::Vec3, u64)>,
    /// the eye of the last update and the speed the margins follow (m a frame).
    motion: (Option<glam::Vec3>, f32),
    trees: bounds::ListBound<bounds::ViewKey>,
    hlod: bounds::ListBound<bounds::ViewKey>,
    now: Option<FrameBounds>,
    // The encoded probe may belong to a count-emulated list. Keep its
    // receipt out of the single probe's bound planner.
    feedback: bounds::Feedback<(FrameBounds, Option<u64>, Option<probe::submitted::Submitted>)>,
    capture: SourceCapture,
    secondary: cluster_geometry::shared::views::Observed,
}

impl DrawBounds {
    fn new(device: &wgpu::Device, object_count: u32, capture: SourceCapture) -> Self {
        Self {
            frame: 0,
            opaque: bounds::ListBound::new(object_count),
            blend: bounds::ListBound::new(object_count),
            shadow: [0; 3].map(|_| bounds::ListBound::new(object_count)),
            probe: bounds::ListBound::new(object_count),
            probe_faces: None,
            probe_asked: None,
            motion: (None, 0.0),
            trees: bounds::ListBound::new(hlod_trees::MAX_BLOCKS),
            hlod: bounds::ListBound::new(hlod::MAX_CELLS),
            now: None,
            feedback: bounds::Feedback::new(device, capture.offset(FB_BYTES)),
            capture,
            secondary: Default::default(),
        }
    }

    fn reset(&mut self) {
        self.feedback.discard_through(self.frame);
        self.secondary.reset();
        self.opaque.reset();
        self.blend.reset();
        for s in &mut self.shadow {
            s.reset();
        }
        self.probe.reset();
        self.probe_faces = None;
        self.probe_asked = None;
        self.motion = (None, 0.0);
        self.trees.reset();
        self.hlod.reset();
    }

    fn park(&mut self) {
        if self.now.take().is_some() {
            self.reset();
        }
    }
}

/// Bytes of the read-back ring's regions (past its stamp): the city's counters,
/// the shadow counters, the probe's, the distant trees', the far layer's.
/// (The sea's patches are one instanced draw: no list to bound.)
const FB_CITY: u64 = 0;
const FB_SHADOW: u64 = 128;
const FB_PROBE: u64 = 192;
const FB_TREES: u64 = 256;
const FB_HLOD: u64 = 288;
const FB_BYTES: u64 = 320;

/// The bounded draws' list for a count word at byte `counter`.
fn city_list(counter: u64) -> usize {
    match counter / 4 { 0 => 0, 1 => 1, 10 => 2, w => 3 + (w - CLASS_WORD as u64) as usize }
}

/// One compacted list in a render pass, by `GpuContext::draw_lists`: with the
/// bounded draws' `bound` (bounds.rs) when the list has one, else
/// `counted::draw_indexed` (list `list` of the count emulation's `lists` to its
/// read-back bound, or without them the indirect count).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_compacted(pass: &mut wgpu::RenderPass<'_>, bound: Option<u32>, lists: Option<&counted::CountedLists>, list: usize, buf: &wgpu::Buffer, offset: u64, count_buf: &wgpu::Buffer, count_offset: u64, max: u32) {
    match bound {
        None => counted::draw_indexed(pass, lists, list, buf, offset, count_buf, count_offset, max),
        Some(b) if b.min(max) > 0 => pass.multi_draw_indexed_indirect(buf, offset, b.min(max)),
        Some(_) => {}
    }
}

/// Empty the first `bound` commands of a list (of `stride` bytes) before its cull appends to them.
pub(crate) fn clear_list(enc: &mut wgpu::CommandEncoder, buf: &wgpu::Buffer, offset: u64, bound: u32, stride: u64) {
    let bytes = (bound as u64 * stride).min(buf.size().saturating_sub(offset));
    if bytes > 0 {
        enc.clear_buffer(buf, offset, Some(bytes));
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient_sky: [f32; 4],
    /// the front probe cube's capture point (xyz) and whether one is in use (w).
    probe_info: [f32; 4],
    copy_step: [f32; 4],
}

pub struct CullReadback {
    pub counters: [u32; COUNTER_WORDS],
    /// Opaque commands as written (compacted, or one slot per object).
    pub draws: Vec<[u32; 5]>,
    /// Transparent commands.
    pub blend_draws: Vec<[u32; 5]>,
}

impl CullReadback {
    pub fn draw_count(&self) -> u32 {
        self.counters[0] + self.counters[1] + self.counters[10] + self.counters[CLASS_WORD as usize..NEAR_WORD as usize + 4].iter().sum::<u32>() // + late opaque, + the city's classes (+ their near lists)
    }
    pub fn triangles(&self) -> u32 {
        self.counters[2]
    }
}

/// The kit maps ready for upload: per layer, the mip chains of albedo
/// (sRGB), normal and ORM. Built off the render thread (`KitUpload::build`).
pub struct KitUpload {
    pub res: u32,
    pub layers: Vec<[Vec<Vec<u8>>; 3]>,
}

impl KitUpload {
    pub fn build(maps: &[eo_assets::kit::BakedMaps]) -> Self {
        Self::build_with_materials(maps, look::shader_features().physical_materials)
    }

    pub fn build_with_materials(maps: &[eo_assets::kit::BakedMaps], physical: bool) -> Self {
        let orm = if physical { authored::MipFilter::Orm } else { authored::MipFilter::Linear };
        let res = maps.first().map(|m| m.res as u32).unwrap_or(1);
        let layers = maps
            .iter()
            .map(|m| {
                let (normal, orm) = authored::mip_chain_normal_orm_with_filter(&m.normal, &m.orm, m.res, orm);
                [
                    authored::mip_chain(&m.albedo, m.res, true),
                    normal,
                    orm,
                ]
            })
            .collect();
        Self { res, layers }
    }
}

pub struct RendererInit<'a> {
    pub vertices: &'a [Vertex],
    pub indices: &'a [u32],
    /// Static objects followed by the model arena's placeholder objects.
    pub objects: &'a [GpuObject],
    /// Vertex and index capacity reserved after the static arrays for models.
    pub extra_vertices: u32,
    pub extra_indices: u32,
    pub materials: &'a [GpuMaterial],
    pub groups: &'a [GpuLodGroup],
    pub hlod_enter_m: f32,
    pub hlod_exit_m: f32,
    /// Texture array layers to allocate for the kit maps, and their size.
    /// Filled later by `upload_kit` (the bake runs off the render thread).
    pub kit_layers: u32,
    pub kit_res: u32,
    pub color_format: wgpu::TextureFormat,
    pub sample_count: u32,
    /// Stress copies of the object table (1 = the real city once).
    pub multiplier: u32,
    /// Also write (object, material) per pixel into an Rg32Uint target (tests).
    pub debug_ids: bool,
    /// First object that may be transparent (the fallback sizes its transparent list from here).
    pub blend_first_object: u32,
}

/// The city and vehicles have independent atlases. Specialize only the
/// shaders drawing this table, so other users of the shared lighting need
/// neither an extra texture binding nor a placeholder array.
fn prepare_gltf_materials(
    ctx: &GpuContext,
    table: &[GpuMaterial],
    atlas: Option<&eo_assets::extension_atlas::Atlas>,
) -> Result<(look::ShaderFeatures, Option<wgpu::TextureView>)> {
    let mut features = look::shader_features();
    features.pbr = features.pbr.for_table(table);
    features.pbr.0 &= !brdf::PbrFeatures::MAPS;
    let Some(atlas) = atlas.filter(|a| features.pbr.maps() && !a.is_empty()) else {
        return Ok((features, None));
    };
    let view = gltf_maps::upload(&ctx.device, &ctx.queue, atlas, !features.pbr.has(brdf::PbrFeatures::SKIP_COMPRESSION))?;
    features.pbr.0 |= brdf::PbrFeatures::MAPS;
    Ok((features, Some(view)))
}

/// Four UV pairs fit one material row. Address the appended rows from the
/// end so ordinary material IDs and stream updates retain their offsets.
fn material_bytes<'a>(materials: &'a [GpuMaterial], pairs: &[[f32; 4]]) -> std::borrow::Cow<'a, [u8]> {
    let raw = bytemuck::cast_slice(materials);
    if pairs.is_empty() { return std::borrow::Cow::Borrowed(raw); }
    let mut data = Vec::with_capacity(raw.len() + pairs.len().div_ceil(4) * 64);
    data.extend_from_slice(raw);
    for group in pairs.chunks(4).rev() {
        data.extend_from_slice(bytemuck::cast_slice(group));
        data.resize(data.len() + (4 - group.len()) * 16, 0);
    }
    std::borrow::Cow::Owned(data)
}

fn gltf_map_bytes(view: &wgpu::TextureView) -> u64 {
    let tex = view.texture();
    let (bw, bh) = tex.format().block_dimensions();
    let block = u64::from(tex.format().block_copy_size(None).expect("glTF map block"));
    (0..tex.mip_level_count())
        .map(|m| u64::from((tex.width() >> m).max(1).div_ceil(bw)) * u64::from((tex.height() >> m).max(1).div_ceil(bh)))
        .sum::<u64>() * u64::from(tex.depth_or_array_layers()) * block
}

/// GPU memory this renderer allocated, by kind.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuBytes {
    pub vertex: u64,
    pub index: u64,
    pub objects: u64,
    pub draws: u64,
    pub materials: u64,
    pub groups: u64,
    pub textures: u64,
}

impl GpuBytes {
    pub fn total(&self) -> u64 {
        self.vertex + self.index + self.objects + self.draws + self.materials + self.groups + self.textures
    }
}

struct ClassPipelines {
    general: wgpu::RenderPipeline,
    street: wgpu::RenderPipeline,
    landmark: wgpu::RenderPipeline,
    /// Optional 4th class (`CITY_SPECIAL`) compiled only when house / structures / tunnels / seabed / station are active.
    special: Option<wgpu::RenderPipeline>,
    /// Optional 5th class (`CITY_GLASS`) compiled when glass/rooms features are active so `CITY_GENERAL` strips rooms.wgsl.
    glass: Option<wgpu::RenderPipeline>,
    /// (`VolumeClasses`) the general and street classes' pipelines with the volumes' code, for
    /// their objects a volume can reach (`general` and `street` are then the volume-free twins).
    general_near: Option<wgpu::RenderPipeline>,
    street_near: Option<wgpu::RenderPipeline>,
}

struct RestirState {
    pass: restir_di::RestirDi,
    device: wgpu::Device,
    prev_vp: [[f32; 4]; 4],
    frame_idx: u32,
}

pub struct Renderer {
    pub object_count: u32,
    /// Objects of one copy (the real table) when multiplied.
    pub base_object_count: u32,
    pub group_count: u32,
    pub compact: bool,
    /// The count emulation's registry (Some without MULTI_DRAW_INDIRECT_COUNT
    /// when the lists are compacted): every emulated list's bound this frame.
    pub counts: Option<std::sync::Arc<counted::Counts>>,
    /// The opaque, transparent and late opaque lists in the emulation.
    main_lists: Option<counted::CountedLists>,
    street_limits: Option<std::sync::Mutex<city_draws::StreetLimits>>,
    /// The last update's camera, and the writes counted then (`vis_writes`,
    /// `vis_added`): a jump is a cut for the emulation; the step, the
    /// motion-aware bounds' (counted.rs `ViewStep`).
    last_view: std::sync::Mutex<Option<(Camera, u64, u64)>>,
    /// Structural writes that invalidate steady bounds (scene resets, multiplier,
    /// far-tree block count changes; counted.rs `ViewStep::quiet`).
    vis_writes: std::sync::atomic::AtomicU64,
    /// Incremental object/group streaming delta (upper bound on newly added
    /// objects in `Target::Object` / `Target::Group` writes) so steady late lists
    /// can add exact headroom instead of falling back to the full early floor.
    vis_added: std::sync::atomic::AtomicU64,
    placed: std::sync::Mutex<shadow_local::Placed>,
    /// The far layer draws without the compacted lists (an adapter without
    /// multi-draw-indirect-count, unless `--no-far-fallback`): fixed-size
    /// lists, see `hlod::HlodGpu::draw` and `hlod_trees::FarTrees::draw`.
    pub far_fallback: bool,
    pub color_format: wgpu::TextureFormat,
    pub sample_count: u32,
    pub debug_ids: bool,
    /// First object that may be transparent (the fallback sizes its transparent list from here).
    pub blend_first: u32,
    /// the compacted lists are drawn with a bounded fixed count (no indirect count; bounds.rs).
    pub bounded: bool,
    draw_bounds: std::sync::Mutex<DrawBounds>,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    object_buf: wgpu::Buffer,
    group_buf: wgpu::Buffer,
    _material_buf: wgpu::Buffer,
    kit_textures: [wgpu::Texture; 3],
    draw_buf: wgpu::Buffer,
    counter_buf: wgpu::Buffer,
    pub cluster_draw: Option<cluster_draw::ClusterDraw>,
    pub light_samples: std::sync::OnceLock<light_samples::Samples>,
    cull_params_buf: wgpu::Buffer,
    frame_buf: wgpu::Buffer,
    lod_pipeline: wgpu::ComputePipeline,
    cull_pipeline: wgpu::ComputePipeline,
    cull_bg: wgpu::BindGroup,
    /// the late cull, the pyramid, the per-object flags; on/off
    /// (`set_occlusion`) and whether the last `update` asked for it.
    late_pipeline: wgpu::ComputePipeline,
    pub occlusion: occlusion::OcclusionGpu,
    occlusion_enabled: std::sync::atomic::AtomicBool,
    occlusion_frame: std::sync::atomic::AtomicBool,
    /// Monolithic opaque pipeline (`CITY_ALL`), compiled only when `class_pipelines` is off or `debug_ids` is on.
    opaque_pipeline: Option<wgpu::RenderPipeline>,
    blend_pipeline: wgpu::RenderPipeline,
    /// (`--glass-rt`) inline fragment ray-query blend pipeline binding `rt_scene` at `@group(2)`,
    /// used ONLY when `rt_scene.live()` AND TLAS was updated for the current view (`eye.y <= 420 m`);
    /// falls back to `blend_pipeline` otherwise to avoid tracing a stale or unbuilt TLAS.
    blend_rt_pipeline: Option<wgpu::RenderPipeline>,
    /// (`--glass-early-tests`, in the lab) both forms of the two glass pipelines.
    glass_pairs: early_tests::GlassPairs,
    /// (`CityClasses`) the opaque pipelines of the general, street, landmark, and optional special
    /// classes, with the classes split (their lists after the late opaque one).
    /// (`VolumeClasses`) the general and street objects a volume can reach in lists of their own.
    volume_classes: bool,
    class_pipelines: Option<ClassPipelines>,
    /// (`CityClasses` + `--rt-gi`/`--rt-reflect`/`--glass-rt`/`--rt-shadows`) matching class
    /// pipelines writing the traced passes' G-buffer, avoiding monolithic uber-shader draws when RT is active.
    class_rt_pipelines: Option<ClassPipelines>,
    vt_control: Option<virtual_texture::split::Pipelines>,
    vt_split: Option<virtual_texture::split::Active>,
    /// (`--vt-visible-feedback`) the page requests of the G-buffer pass
    vt_visible: Option<virtual_texture::visible::Requests>,
    vt_counting: Option<ClassPipelines>,
    /// (`--city-depth-first`) the class pipelines' depth twins; the lab's builds share it
    city_solid: Option<city_solid::Pairs>,
    /// (`--city-bins`) the opaque city's faces, and a shader for each material on screen
    city_bins: Option<city_bins::CityBins>,
    /// (`--city-counts`) the cull's counts by kind, copied out without a wait
    city_counts: Option<city_counts::Counts>,
    model_lods: Option<std::sync::Arc<model_lods::ModelLods>>, // (`--model-lods`)
    /// (`--glass-by-material`) the see-through city in the order of its table, plain glass with a shader of its own
    glass_runs: Option<glass_runs::GlassRuns>,
    /// (`EO_LIVE_GAME=1`) the class recipe and the installed real-frame reload, if any.
    live_game: Option<live_game::LiveGame>,
    /// (the resident lab, `EO_LAB_DIR`) the city's class pipelines' builder, kept (lab.rs).
    lab_city: Option<lab::CityBuild>,
    /// (the resident lab) the traced passes this renderer had when `lab_rebuild_traced` first
    /// ran, so a rebuild that stopped half-way brings the rest back the next time (lab.rs).
    lab_traced: Option<lab::TracedPasses>,
    /// (the resident lab) what the city's cull compiled in (clusters, the virtual plan).
    lab_cull: Option<(bool, bool)>,
    /// (`--rt-gi`, `--rt-reflect`, `--glass-rt`, `--rt-shadows`) `opaque_pipeline` writing the traced passes' G-buffer (fallback when `CityClasses` is off).
    opaque_rt_pipeline: Option<wgpu::RenderPipeline>,
    /// one per probe front cube (made with the renderer and when the street
    /// sets or the detail sheet arrive; a capture flips the index, nothing is made mid-play).
    draw_bg: std::sync::Mutex<[wgpu::BindGroup; 2]>,
    /// (`--glass-rt` + park maps) Group 0 bind group & layout for `blend_rt_pipeline` omitting
    /// opaque-ground-only `park_margins` (33-34) and `park_aerial` (35-36) bindings so the
    /// 3-group pipeline layout stays within Apple Metal's 29 fragment buffer limit.
    blend_rt_draw_bg: Option<std::sync::Mutex<[wgpu::BindGroup; 2]>>,
    blend_rt_draw_bgl: Option<wgpu::BindGroupLayout>,
    /// (`--glass-reproject`, with `--glass-rt`) group 3 of `blend_rt_pipeline`: the transparent
    /// panes write how far down each pixel's ray their reflection's mirror image lies, and the
    /// resolve reprojects the glass's history by it (`GlassHit`; made at the scene's size).
    glass_hit_bgl: Option<(wgpu::BindGroupLayout, bool)>,
    glass_hit: std::sync::Mutex<Option<GlassHit>>,
    /// group 0 of the probe face pass (the probe frame uniform). hitch2: per front cube.
    probe_draw_bg: std::sync::Mutex<[wgpu::BindGroup; 2]>,
    /// the scene probe.
    pub probe: probe::ProbeGpu,
    /// (`--npc-hero`) the hero's 64 px street reflection and SH9 bounce probe round the
    /// nearest hero, and its six faces' group 0s for both front cubes (None without it).
    hero_probe: Option<people_hero_probe::HeroProbeGpu>,
    hero_probe_draw_bgs: Option<std::sync::Mutex<[[wgpu::BindGroup; 6]; 2]>>,
    // what group 0 is rebuilt from when the street sets arrive.
    draw_bgl: wgpu::BindGroupLayout,
    kit_sampler: wgpu::Sampler,
    street_sampler: wgpu::Sampler,
    /// the street's scanned sets (albedo sRGB, NRA), 1 x 1 until uploaded.
    street_textures: std::sync::Mutex<[wgpu::Texture; 2]>,
    /// The look: light rig, sky, sun shadows, HDR target and post (look.rs).
    pub look: look::LookGpu,
    /// appearance, weathering and the detail sheet (group 0 bindings 10-13).
    pub facade: facade::FacadeGpu,
    /// the shop signs' lettering (group 0 binding 28, stage S1).
    pub signs: sign_letters::SignLettersGpu,
    /// the open ground's colour from the aerial survey (`--no-aerial-ground`; a 1 x 1 stand-in without it).
    pub aerial: aerial_ground::AerialGround,
    /// the 24-room interior parallax texture array (group 0 bindings 30 & 33, rooms.rs).
    pub rooms: rooms::RoomsGpu,
    /// (`--hybrid-rooms`) Stage 2 Tier A real instanced 3D interior rooms (shells + Blender furniture).
    pub hybrid_rooms: Option<hybrid_rooms::HybridRoomsGpu>,
    /// The rear yards' ground classes (`--yard-detail`), group 0 binding 31.
    pub yards: yards::YardGroundGpu,
    /// Per-vertex streetscape layout semantics (`--streetscape-look`), group 0 binding 32.
    pub street_sem: street::StreetSemGpu,
    park_margins: Option<(wgpu::TextureView, wgpu::Buffer)>,
    park_aerial: Option<(wgpu::TextureView, wgpu::Buffer)>,
    /// (`--park-aaa-assets`) the true-4K park PBR arrays (group 0 bindings 38-40, park_pbr4k.rs).
    park_pbr4k: Option<park_pbr4k::ParkPbr4kGpu>,
    /// (`--subway-art`) High-res UV0 station signs & backlit ad posters (group 0 binding 41, station.rs;
    /// 38-40 are the park's 4K arrays).
    station_signs: Option<(wgpu::Texture, wgpu::TextureView)>,
    gltf_maps: Option<wgpu::TextureView>,
    /// runtime switches (facade::RUN_*), read by draw.wgsl from the frame uniform.
    pub facade_flags: std::sync::atomic::AtomicU32,
    pub bytes: GpuBytes,
    pub multiplier: u32,
    pub hlod_enter_m: f32,
    pub hlod_exit_m: f32,
    pub texture_layers: u32,
    pub texture_res: u32,
    pub material_count: u32,
    pub vertex_capacity: u32,
    pub index_capacity: u32,
    /// Kit LOD radii (see `CullParams::kit`).
    pub kit_radii: [f32; 4],
    /// (`--lens-detail`) what the buildings' bands are multiplied by this frame.
    pub reach: lens_detail::Reach,
    /// Street LOD radii (see `CullParams::street`).
    pub street_radii: [f32; 4],
    /// moving things (cars, people, the player), attached once their library is loaded.
    pub agents: std::sync::OnceLock<agents::AgentsGpu>,
    /// static street props (signals, signs, trees, pads), attached once their library is cooked.
    pub props: std::sync::OnceLock<props::PropsGpu>,
    grove_sources: Option<rigid_vegetation::grove::Sources>,
    /// the ground vegetation and hill rock near the camera (`groundcover`; nothing attached draws nothing).
    pub groundcover: groundcover::GroundCover,
    /// bytes written through `write` since the last `update` (the
    /// frame's streaming uploads); a frame over `PROBE_DEFER_UPLOAD_BYTES`
    /// draws no probe face.
    frame_upload_bytes: std::sync::atomic::AtomicU64,
    /// the sea (water.rs), attached once its shore field and spectrum are built.
    pub water: std::sync::OnceLock<water::WaterGpu>,
    pub ocean_life: std::sync::OnceLock<ocean_life::OceanLife>,
    /// the surf strip (surf.rs), attached after the water.
    pub surf: std::sync::OnceLock<surf::SurfGpu>,
    /// the far terrain (farshore.rs), attached once its cooked heightfield is read.
    pub farshore: std::sync::OnceLock<farshore::FarShoreGpu>,
    planet: Option<planet::Draw>,
    /// (`--planet-trees`) the regional view's own instances over the props library.
    planet_plants: std::sync::OnceLock<Box<planet::PlantLibrary>>,
    pub mesh_decals: std::sync::OnceLock<mesh_decals::MeshDecalsGpu>,
    tyre_fx: std::sync::OnceLock<tyre_fx::TyreFxGpu>,
    /// the bridges' wire members (landmarks.rs); their solids are static objects of the table.
    pub landmarks: std::sync::OnceLock<landmarks::LandmarksGpu>,
    /// the CC0 scanned sets, their tables and the street decal grid (group 0 bindings 17-27).
    pub cc0: cc0::Cc0Gpu,
    /// the camera's widened view each frame, which the streamers
    /// gate their best-quality layer by (off unless `set_view_detail` turns it on).
    pub view: std::sync::Mutex<view_detail::ViewTracker>,
    /// per LOD group its far cell (written once, `write_hlod_map`), per
    /// group the far layer's state (the LOD pass writes it; draw.wgsl and the
    /// far layer read it), per cell its residency (the far layer's streamer).
    pub hlod_map_buf: wgpu::Buffer,
    pub hlod_state_buf: wgpu::Buffer,
    pub hlod_flags_buf: wgpu::Buffer,
    /// the far layer (hlod.rs), attached once (`attach_hlod`).
    pub hlod: std::sync::OnceLock<hlod::HlodGpu>,
    /// the far street lamps by night (stage 3) and the distant trees (stage 4).
    pub hlod_lights: std::sync::OnceLock<hlod_lights::FarLights>,
    /// (`--far-car-lights`) none without the switch.
    pub far_cars: std::sync::OnceLock<far_cars::FarCars>,
    pub hlod_trees: std::sync::OnceLock<hlod_trees::FarTrees>,
    /// the lighting additions' hooks (`look.options.lighting` says which are
    /// on) and their own timestamp set (`set_lighting_timestamps`).
    pub far_shadow: far_shadow::FarShadowGpu,
    pub ambient: ambient::AmbientGpu,
    /// citywide 2.5D skyline heightfield + horizon sky-vis / bent normal (group 1 binding 24).
    pub skyline_field: std::sync::OnceLock<skyline_field::SkylineFieldGpu>,
    /// unified camera-local 2D liquid shallow-water solver & 4-channel phase memory (group 1 bindings 25-26).
    pub liquid: liquid::LiquidGpu,
    /// the probe grid (`--probe-grid`), attached once (`attach_probe_grid`).
    pub probe_grid: probe_grid::ProbeGridGpu,
    /// (the resident lab) what the probes' face passes are made from.
    lab_probe_face: Option<probe::LabFace>,
    pub light_shadow: light_shadow::LightShadowGpu,
    pub lit_fog: lit_fog::LitFogGpu,
    lighting_ts: lighting::LightingTimer,
    city_probe: Option<city_probe::Pending>,
    city_shaded: Option<city_probe::shaded::Pipelines>,
    /// (empty unless `--split-finish`) the workers that finish an armed
    /// frame's parts (split_finish.rs, `attach_split_finish`).
    split_finish: std::sync::OnceLock<std::sync::Arc<split_finish::FinishPool>>,
    /// (`--rt-gi`, `--rt-reflect`, `--rt-shadows`, `--radiance-cache`) the traced scene
    /// (rt_scene.rs), the 3-cascade DDGI radiance cache (radiance_cache.rs), the G-buffer
    /// and composite (rt_composite.rs), the ray-traced diffuse light (rt_gi.rs), reflections
    /// (rt_reflect.rs) and primary sun shadows (rt_shadow.rs), with their options and a
    /// device with ray queries.
    queue: wgpu::Queue,
    rt_scene: Option<rt_scene::RtScene>,
    radiance_cache: Option<radiance_cache::RadianceCache>,
    rc_frame: std::sync::atomic::AtomicU32,
    restir_di: Option<std::sync::Mutex<RestirState>>,
    rt_composite: Option<rt_composite::RtComposite>,
    rt_receivers: bool,
    rt_gi: Option<rt_gi::RtGi>,
    lumen_depths: Option<Box<rt_gi::lumen::screen::Depths>>,
    lumen_lamps: rt_gi::lumen::history::LampState,
    rt_reflect: Option<rt_reflect::RtReflect>,
    rt_shadow: Option<rt_shadow::RtShadow>,
    /// (`--rt-contact`) the traced near-field occlusion folded into the occlusion target.
    rt_contact: Option<rt_contact::RtContact>,
    /// (`--light-field`) the radiance cache written into the occlusion target for the forward passes.
    light_field: Option<light_field::LightField>,
    /// (`--path-trace`) the multi-bounce path tracer, in `rt_gi`'s place when on.
    rt_path_trace: Option<rt_path_trace::RtPathTrace>,
    /// (`--sharc` / `--realtime-pt`) NVIDIA-style world-space Spatial Hash Radiance Cache.
    rt_sharc: Option<rt_sharc::RtSharc>,
    /// (`--restir-di` / `--realtime-pt`) NVIDIA ReSTIR DI direct local-light resampling pass.
    rt_restir_di: Option<rt_restir_di::RtRestirDi>,
    /// grade-separated roads, attached once built (`attach_structures`).
    pub structures: std::sync::OnceLock<structures::StructuresGpu>,
    /// (no multi-draw-indirect-count) the CPU copy of the object table and the
    /// conservative ranges the fixed-slot lists are drawn in (`draw_ranges`;
    /// None: the whole lists, as before: `--no-draw-ranges`, the compacted lists, a stress copy).
    ranges: Option<std::sync::Mutex<draw_ranges::DrawRanges>>,
    /// the shadow lists' bounds from the CPU copy of the object table (None: no `--shadow-draw-bounds`, or a stress copy).
    shadow_casters: Option<std::sync::Mutex<shadow_bounds::ShadowBounds>>,
    /// this frame's ranges of the camera's opaque list and transparent list (slots), set by `update`.
    frame_ranges: std::sync::Mutex<Option<(draw_ranges::Ranges, draw_ranges::Ranges)>>,
    /// this frame's 6 camera frustum planes (set by `update`, used for CPU-side overlay culling).
    last_frustum: std::sync::Mutex<Option<[[f32; 4]; 6]>>,
    /// The same camera's eye (`glass_runs`' back to front order).
    last_eye: std::sync::Mutex<[f32; 3]>,
    /// photo mode's depth of field and finish (photo_mode.rs); nothing runs until a photo is set.
    pub photo_mode: photo_mode::PhotoModeGpu,
    /// (`--scale-card`) the scene depth is stored after the frame for a bench to read back
    /// (`set_keep_depth`; off: the depth is kept or discarded as before).
    keep_depth_readback: std::sync::atomic::AtomicBool,
    /// Pillar 5 subtle real-time gameplay depth of field (`--dof`; `None` when compiled out for 0 VRAM on `medium`).
    pub dof: Option<dof::DofPass>,
    /// Pillar 5 per-pixel camera & object motion blur (`--motion-blur`; `None` when compiled out for 0 VRAM on `medium`).
    pub motion_blur: Option<motion_blur::MotionBlurPass>,
    /// Pure-WGSL compute CMAA2 spatial anti-aliasing (`--cmaa2`; lazy-initialized on first live use for 0 VRAM when off).
    pub cmaa2: std::sync::OnceLock<cmaa2::Cmaa2Pass>,
    /// Native Apple MetalFX Temporal Scaler (`--metalfx`; lazy-initialized on first live use for 0 VRAM when off).
    pub metalfx: std::sync::OnceLock<metalfx::MetalFxPass>,
    /// (`--dynamic-res`) Closed-loop dynamic resolution controller (zero allocations on scale changes).
    drs: std::sync::Mutex<drs::DrsController>,
}

/// a frame that uploads this much (a quarter of the default 4 MiB budget)
/// moves its scene-probe face to a later frame.
pub const PROBE_DEFER_UPLOAD_BYTES: u64 = 1 << 20;

/// the per-target byte slot of a write (`hitch::WRITE_TARGET_NAMES`).
fn hitch_target(t: upload::Target) -> usize {
    use upload::Target;
    match t {
        Target::Vertex => 0,
        Target::Index => 1,
        Target::Object => 2,
        Target::Group => 3,
        Target::Age => 4,
        Target::Texture { .. } => 5,
        Target::PropInstances => 6,
        Target::PropWires => 7,
        Target::PropLights | Target::DistrictLights { .. } => 8,
        Target::Cc0Texture { .. } => 5, // counted with the textures
        Target::Cc0Grid | Target::Cc0Decals => 10, // the street decal grid and records
        Target::StreetSemantics => 0, // streamed with the street vertices (`--streetscape-look`)
        Target::AmbientVolume { .. } | Target::AmbientPlane { .. } => 5, // the ambient volume and plane, with the textures (lighting)
    }
}

/// A square 2D texture array with a full mip chain; `layers` layers (at
/// least one), left for `write_array_layer`. Returns it and its byte size.
fn texture_array(ctx: &GpuContext, label: &str, format: wgpu::TextureFormat, res: u32, layers: u32) -> (wgpu::Texture, u64) {
    let mips = if res > 1 { res.ilog2() + 1 } else { 1 };
    let layers = layers.max(1);
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layers },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC, // + COPY_SRC (the upload test reads it back)
        view_formats: &[],
    });
    let bytes: u64 = (0..mips).map(|m| ((res >> m).max(1) as u64).pow(2) * 4).sum::<u64>() * layers as u64;
    (tex, bytes)
}

fn array_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

/// (`--glass-reproject`) the transparent panes' mirror-image distances (metres down the pixel's ray; 0: no pane).
const GLASS_HIT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// (`--glass-reproject`) The panes' mirror-image distances at the scene's size and the group 3
/// bind group `draw-blend-rt` writes them through (made again when the scene's size changes).
#[derive(Clone)]
struct GlassHit {
    size: (u32, u32),
    depth: wgpu::Texture,
    view: wgpu::TextureView,
    front: Option<wgpu::TextureView>,
    bg: wgpu::BindGroup,
}

/// Group 0 of the city pipelines.
#[allow(clippy::too_many_arguments)]
fn make_draw_bg(
    d: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buf: &wgpu::Buffer,
    object_buf: &wgpu::Buffer,
    material_buf: &wgpu::Buffer,
    kit: [&wgpu::Texture; 3],
    sampler: &wgpu::Sampler,
    street: [&wgpu::Texture; 2],
    street_sampler: &wgpu::Sampler,
    facade: &facade::FacadeGpu, // facade
    probe_view: &wgpu::TextureView, // the front probe cube
    probe_sampler: &wgpu::Sampler,
    probe_sh: &wgpu::Buffer,
    cc0: &cc0::Cc0Gpu, // cc0
    counter_clone: Option<&wgpu::Buffer>,
    signs: &wgpu::TextureView, // the shop signs' lettering (stage S1)
    aerial: &wgpu::TextureView, // the open ground's colour from the aerial survey (`--no-aerial-ground`)
    rooms: &wgpu::TextureView, // 24-room interior parallax texture array (rooms.rs)
    rooms_nrd: &wgpu::TextureView, // 24-room linear NRD texture array (`--hybrid-rooms`, rooms.rs)
    yards: Option<&wgpu::Buffer>, // the rear yards' ground classes (`--yard-detail`; omitted for `draw-blend-rt`)
    street_sem: &wgpu::Buffer, // per-vertex streetscape layout semantics (`--streetscape-look`)
    margins: Option<&(wgpu::TextureView, wgpu::Buffer)>,
    park_aerial: Option<&(wgpu::TextureView, wgpu::Buffer)>,
    park_pbr4k: Option<&park_pbr4k::ParkPbr4kGpu>, // the true-4K park PBR arrays (`--park-aaa-assets`, bindings 38-40)
    station_signs: Option<&wgpu::TextureView>, // the station's signs and posters (`--subway-art`, binding 41)
    gltf_maps: Option<&wgpu::TextureView>,
) -> wgpu::BindGroup {
    let (av, nv, mv) = (array_view(kit[0]), array_view(kit[1]), array_view(kit[2]));
    let cb = cc0.bind(); // cc0
    let (sa, sn) = (array_view(street[0]), array_view(street[1]));
    let fdv = facade.detail.lock().unwrap().create_view(&Default::default()); // facade
    let pbr4k_views = park_pbr4k.map(|p| p.views());
    let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: object_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: material_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&av) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&nv) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&mv) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&sa) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&sn) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(street_sampler) },
            // per-building appearance, authored weathering, the detail sheet.
            wgpu::BindGroupEntry { binding: 10, resource: facade.age_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 11, resource: facade.weather_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&fdv) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::Sampler(&facade.detail_sampler) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(probe_view) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(probe_sampler) },
            wgpu::BindGroupEntry { binding: 16, resource: probe_sh.as_entire_binding() },
            // the material and decal arrays, their sampler, the tables, the street decal grid and records.
            wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&cb.mat[0]) },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&cb.mat[1]) },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&cb.mat[2]) },
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Sampler(&cc0.sampler) },
            wgpu::BindGroupEntry { binding: 21, resource: counter_clone.unwrap_or(&cb.mats).as_entire_binding() },
            wgpu::BindGroupEntry { binding: 22, resource: cb.layers.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(&cb.decal[0]) },
            wgpu::BindGroupEntry { binding: 24, resource: wgpu::BindingResource::TextureView(&cb.decal[1]) },
            wgpu::BindGroupEntry { binding: 25, resource: wgpu::BindingResource::TextureView(&cb.decal[2]) },
            wgpu::BindGroupEntry { binding: 26, resource: cb.grid.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 27, resource: cb.decals.as_entire_binding() },
            // the shop signs' lettering (stage S1; a stand-in without the facade clutter).
            wgpu::BindGroupEntry { binding: 28, resource: wgpu::BindingResource::TextureView(signs) },
            // the open ground's colour from the aerial survey (`--no-aerial-ground`; aerial_ground.rs).
            wgpu::BindGroupEntry { binding: 29, resource: wgpu::BindingResource::TextureView(aerial) },
            // 24-room interior parallax texture array (rooms.rs; stand-in with `--no-room-atlas`).
            wgpu::BindGroupEntry { binding: 30, resource: wgpu::BindingResource::TextureView(rooms) },
            // per-vertex streetscape layout semantics (`--streetscape-look`, street.rs; 32B placeholder without it).
            wgpu::BindGroupEntry { binding: 32, resource: street_sem.as_entire_binding() },
            // 24-room linear NRD interior texture array (`--hybrid-rooms`, rooms.rs; 1x1 neutral stand-in when off).
            wgpu::BindGroupEntry { binding: 37, resource: wgpu::BindingResource::TextureView(rooms_nrd) },
    ];
    if let Some(yards) = yards {
        // the rear yards' ground classes (`--yard-detail`, yards.rs; the header alone without it).
        entries.push(wgpu::BindGroupEntry { binding: 31, resource: yards.as_entire_binding() });
    }
    if let Some((map, coordinates)) = margins {
        entries.extend([
            wgpu::BindGroupEntry { binding: 33, resource: wgpu::BindingResource::TextureView(map) },
            wgpu::BindGroupEntry { binding: 34, resource: coordinates.as_entire_binding() },
        ]);
    }
    if let Some((map, coordinates)) = park_aerial {
        entries.extend([
            wgpu::BindGroupEntry { binding: 35, resource: wgpu::BindingResource::TextureView(map) },
            wgpu::BindGroupEntry { binding: 36, resource: coordinates.as_entire_binding() },
        ]);
    }
    if let Some([albedo, normal, rhm]) = &pbr4k_views {
        entries.extend([
            wgpu::BindGroupEntry { binding: 38, resource: wgpu::BindingResource::TextureView(albedo) },
            wgpu::BindGroupEntry { binding: 39, resource: wgpu::BindingResource::TextureView(normal) },
            wgpu::BindGroupEntry { binding: 40, resource: wgpu::BindingResource::TextureView(rhm) },
        ]);
    }
    // the station's signs and posters (draw.wgsl `st_signs`) at 41: 38-40 are the park's 4K arrays,
    // and the two can be on together.
    if let Some(view) = station_signs {
        entries.push(wgpu::BindGroupEntry { binding: 41, resource: wgpu::BindingResource::TextureView(view) });
    }
    if let Some(view) = gltf_maps {
        entries.push(wgpu::BindGroupEntry { binding: 42, resource: wgpu::BindingResource::TextureView(view) });
    }
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("draw-bg"), layout, entries: &entries })
}

/// cull.wgsl with (clusters, the virtual plan) their parts, the pyramid test, the set's near
/// rule, the far layer's switch and band and the city's classes.
pub(crate) fn city_cull_source(clusters: bool, virtual_plan: bool) -> String {
    let src = city_counts::source(format!("{}\n{}{}{}{}", cluster_draw::cull_source(crate::wgsl!("cull.wgsl"), clusters, virtual_plan), occlusion::OCCLUSION_WGSL, landmarks::cull_constants_wgsl(), hlod::cull_constants_wgsl(), CityClasses::cull_wgsl()), city_counts::on());
    model_lods::cull_source(src, model_lods::on())
}

/// Strip opaque-ground-only `yd_map` (binding 31), `park_margins` (bindings 33-34), and
/// `park_aerial` (bindings 35-36) declarations from the `draw-blend-rt` shader source so its
/// Group 0 layout omits those fragment buffers and stays within Apple Metal's 29-buffer limit.
pub(crate) fn strip_park_bindings_for_blend_rt(mut src: String) -> String {
    let yards_src = crate::wgsl!("yards.wgsl");
    if src.contains(yards_src) {
        src = src.replacen(yards_src, yards::YD_STUB_WGSL, 1);
    }
    let margins_src = crate::wgsl!("park_margins.wgsl");
    if src.contains(margins_src) {
        src = src.replacen(
            margins_src,
            "\nfn park_margin_sample(p:vec2<f32>) -> vec4<f32> {return vec4<f32>(3.0,9.0,-128.0,0.0); }\n",
            1,
        );
    }
    let aerial_src = crate::wgsl!("park_aerial.wgsl");
    if src.contains(aerial_src) {
        src = src.replacen(
            aerial_src,
            "\nfn park_observation(p:vec2<f32>, dx:vec2<f32>, dy:vec2<f32>) -> vec4<f32> {return vec4<f32>(0.0); }\n",
            1,
        );
    }
    src.replace("const SF_PARK_MARGINS: bool = true;", "const SF_PARK_MARGINS: bool = false;")
        .replace("const SF_PARK_AERIAL_GROUND: bool = true;", "const SF_PARK_AERIAL_GROUND: bool = false;")
}

/// Filter static city objects before `rt_scene::static_cells` so transparent `cast: false`
/// landmark glazing (Conservatory dome/barrel/fanlight roof-glazing `SURFACE_PRECAST` `-1.0`
/// and blended `glass-pane` windows on Conservatory & Windmills), alpha-cutout (`F_ALPHA_MASK`)
/// park foliage cards (millions of double-sided micro-triangles inside the
/// Conservatory), and tiny non-shadow
/// `LOD_PARK_AAA` tabletop props are excluded from opaque RT acceleration structures.
/// Array indices are preserved 1:1 (excluded entries get `copy = 1`) so `rt_scene::traced_models()`
/// ranges stay exact; opaque landmarks, pools, park paths, hero boulders/benches/barrels, and
/// hollow city buildings are untouched.
fn rt_static_objects(objects: &[GpuObject], materials: &[GpuMaterial]) -> Vec<GpuObject> {
    let mut out = objects.to_vec();
    let no_shadow = scene::ObjectKind::LandmarkNoShadow as u32;
    let f = look::shader_features();
    for o in &mut out {
        if o.copy != 0 {
            continue;
        }
        let mat = materials.get(o.material as usize);
        // Bit 20 alone is also a glass transmittance bit. Only a UV0
        // material can request a cutout. Blended panes do not block rays.
        let skip = if f.trace_authored {
            (o.kind & scene::BLEND_BIT) != 0 || mat.is_some_and(|m| {
                m.is_blend() || (m.uses_uv0_cutout() && (!f.park_aaa || o.lod_role == scene::LOD_PARK_AAA))
            })
        } else {
            mat.is_some_and(|m| (m.flags & authored::F_ALPHA_MASK) != 0)
        };
        if skip || (o.lod_role == scene::LOD_PARK_AAA && o.far_index_count == 0) {
            o.copy = 1;
            continue;
        }
        if (o.kind & 255) != no_shadow {
            continue;
        }
        let is_blended_glass = (o.kind & scene::BLEND_BIT) != 0;
        let is_conservatory_roof_glazing = mat.is_some_and(|m| {
            let surf = ((m.flags >> landmarks::SURFACE_SHIFT) & 7)
                | ((m.flags >> landmarks::SURFACE_HIGH_SHIFT) & 8);
            surf == landmarks::SURFACE_PRECAST && (m.rough_flatten + 1.0).abs() < 0.05
        });
        if is_blended_glass || is_conservatory_roof_glazing {
            o.copy = 1;
        }
    }
    out
}

/// Tag opaque alpha-cutout (`F_ALPHA_MASK`) park foliage objects with `FITTED_FLOOR_BIT`
/// so `cull.wgsl::city_class` routes them to `CITY_SPECIAL` (where `discard;` lives) while
/// `CITY_GENERAL`, `CITY_LANDMARK`, and `CITY_STREET` stay strictly discard-free for TBDR Early-Z.
fn route_alpha_mask_to_special(objects: &mut [GpuObject], materials: &[GpuMaterial]) {
    for o in objects {
        if (o.kind & scene::BLEND_BIT) == 0
            && materials
                .get(o.material as usize)
                .is_some_and(GpuMaterial::uses_uv0_cutout)
        {
            o.kind |= scene::FITTED_FLOOR_BIT;
        }
    }
}

fn write_array_layer(queue: &wgpu::Queue, tex: &wgpu::Texture, layer: u32, chain: &[Vec<u8>]) {
    let res = tex.width();
    for (mip, level) in chain.iter().enumerate().take(tex.mip_level_count() as usize) {
        let r = (res >> mip).max(1);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip as u32,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            level,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
            wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
        );
    }
}

impl Renderer {
    /// The static scene alone: footprints everywhere, the vertex-colour material, no textures.
    pub fn new(ctx: &GpuContext, scene: &Scene, color_format: wgpu::TextureFormat, sample_count: u32) -> Result<Self> {
        Self::new_multiplied(ctx, scene, color_format, sample_count, 1)
    }

    /// Stress variant of `new`: every object `n` times (see `scene::multiply_objects`).
    pub fn new_multiplied(ctx: &GpuContext, scene: &Scene, color_format: wgpu::TextureFormat, sample_count: u32, n: u32) -> Result<Self> {
        let materials = [GpuMaterial::vertex_colour()];
        Self::from_init(
            ctx,
            &RendererInit {
                vertices: &scene.vertices,
                indices: &scene.indices,
                objects: &scene.objects,
                extra_vertices: 0,
                extra_indices: 0,
                materials: &materials,
                groups: &[],
                hlod_enter_m: 0.0,
                hlod_exit_m: 0.0,
                kit_layers: 0,
                kit_res: 1,
                color_format,
                sample_count,
                multiplier: n,
                debug_ids: false,
                blend_first_object: 0,
            },
        )
    }

    /// Bare parts (tests): one material, no groups, no textures.
    pub fn from_parts(
        ctx: &GpuContext,
        vertices: &[Vertex],
        indices: &[u32],
        objects: &[GpuObject],
        color_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Result<Self> {
        let materials = [GpuMaterial::vertex_colour()];
        Self::from_init(
            ctx,
            &RendererInit {
                vertices,
                indices,
                objects,
                extra_vertices: 0,
                extra_indices: 0,
                materials: &materials,
                groups: &[],
                hlod_enter_m: 0.0,
                hlod_exit_m: 0.0,
                kit_layers: 0,
                kit_res: 1,
                color_format,
                sample_count,
                multiplier: 1,
                debug_ids: false,
                blend_first_object: 0,
            },
        )
    }

    pub fn from_init(ctx: &GpuContext, init: &RendererInit) -> Result<Self> {
        Self::from_init_with_margins(ctx, init, None)
    }

    pub fn from_init_with_margins(ctx: &GpuContext, init: &RendererInit, field: Option<&eo_landmarks::park_margins::Margins>) -> Result<Self> {
        Self::from_init_with_park_surfaces(ctx, init, field, None)
    }

    pub fn from_init_with_park_surfaces(ctx: &GpuContext, init: &RendererInit,
        field: Option<&eo_landmarks::park_margins::Margins>,
        survey: Option<&eo_landmarks::park_surface::SurfaceMap>) -> Result<Self> {
        Self::from_init_with_clusters(ctx, init, field, survey, None)
    }

    pub fn from_init_with_clusters(
        ctx: &GpuContext,
        init: &RendererInit<'_>,
        field: Option<&eo_landmarks::park_margins::Margins>,
        survey: Option<&eo_landmarks::park_surface::SurfaceMap>,
        clusters: Option<cluster_geometry::Cooked>,
    ) -> Result<Self> {
        Self::from_init_with_maps(ctx, init, field, survey, clusters, None)
    }

    /// Like `from_init_with_clusters`, with the optional glTF extension atlas
    /// referenced by this draw's material table.
    pub fn from_init_with_maps(
        ctx: &GpuContext,
        init: &RendererInit<'_>,
        field: Option<&eo_landmarks::park_margins::Margins>,
        survey: Option<&eo_landmarks::park_surface::SurfaceMap>,
        clusters: Option<cluster_geometry::Cooked>,
        gltf_maps: Option<&eo_assets::extension_atlas::Atlas>,
    ) -> Result<Self> {
        Self::from_init_with_clip_views(ctx, init, field, survey, clusters, gltf_maps, false)
    }

    /// Opt-in clip diagnostics for the bounded sun and reflection draw lists.
    pub fn from_init_with_clip_views(
        ctx: &GpuContext,
        init: &RendererInit<'_>,
        field: Option<&eo_landmarks::park_margins::Margins>,
        survey: Option<&eo_landmarks::park_surface::SurfaceMap>,
        clusters: Option<cluster_geometry::Cooked>,
        gltf_maps: Option<&eo_assets::extension_atlas::Atlas>,
        capture_secondary: bool,
    ) -> Result<Self> {
        // Serialize Renderer construction across threads in the same process so
        // parallel GPU tests do not thrash Apple's MTLCompiler on identical
        // shaders simultaneously. The first thread warms the driver shader cache
        // and subsequent threads hit it in ~1-2s instead of stalling for minutes.
        static RENDERER_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _init_guard = RENDERER_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let d = &ctx.device;
        let limits = d.limits();
        let n = init.multiplier.max(1);
        let rt_features = look::shader_features();
        furnished_rooms::load(ctx.device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC)); // before any shader asks
        let uv_pairs = gltf_maps.map_or(&[][..], |atlas| atlas.uv_pairs.as_slice());
        let (mut city_features, gltf_maps) = prepare_gltf_materials(ctx, init.materials, gltf_maps)?;
        // Prop and agent libraries have independent materials and shader features.
        city_features.brushed_metal = city_features.brushed_metal_active()
            && finish::city_uses_brushing(init.materials, 0);
        let blend_features = look::ShaderFeatures { brushed_metal: false, ..city_features };
        // the city's opaque classes split (`CityClasses`): with the compacted
        // lists only, not with the bounded draws' guards (they bound three
        // lists). Kept active when `rt_live` is true via `class_rt_pipelines`.
        let classes = ctx.compaction() && !ctx.bounded_draws && CityClasses::wanted();
        let special_active = classes
            && (rt_features.house
                || rt_features.structures
                || rt_features.tunnels
                || rt_features.seabed
                || rt_features.park_aaa
                || rt_features.station);
        // (`CITY_GLASS`) the opaque glass's own class lists
        let glass_active = classes && !init.debug_ids && city_glass_active();
        // (`VolumeClasses`) the general and street objects a volume can reach in lists of their
        // own (the real city only: the stress copies' bounds are not where their offset draws them)
        let volume_classes = classes && n == 1 && VolumeClasses::wanted() && rt_features.interior_volumes_active();
        let mut objects: Vec<GpuObject> =
            if n > 1 { scene::multiply_objects(init.objects, n) } else { init.objects.to_vec() };
        if special_active && rt_features.park_aaa {
            route_alpha_mask_to_special(&mut objects, init.materials);
        }
        let vertex_capacity = init.vertices.len() as u32 + init.extra_vertices;
        // (`--model-lods`) the levels' indices go after every other range.
        let lod_base = init.indices.len() as u32 + init.extra_indices;
        let lod_plan = model_lods::on().then(|| model_lods::plan(init.objects, init.vertices, init.indices, init.materials, lod_base));
        let index_capacity = lod_base + lod_plan.as_ref().map_or(0, |p| p.indices.len() as u32);
        let vb_bytes = vertex_capacity as u64 * std::mem::size_of::<Vertex>() as u64;
        let ib_bytes = index_capacity as u64 * 4;
        let clusters = clusters.filter(|c| n == 1 && (!c.clusters.is_empty() || c.stream_kit.is_some()));
        let virtual_plan = clusters.as_ref()
            .map(|c| cluster_draw::arena::Plan::reserve(c, vb_bytes, ib_bytes, &limits))
            .transpose()?.flatten();
        let (vb_bytes, ib_bytes) = virtual_plan.map_or((vb_bytes, ib_bytes), |p| (p.vb_bytes, p.ib_bytes));
        let ob_bytes = (objects.len().max(1) * std::mem::size_of::<GpuObject>()) as u64;
        for (what, b) in [("vertex", vb_bytes), ("index", ib_bytes), ("object", ob_bytes)] {
            if b > limits.max_buffer_size {
                return Err(anyhow!("{what} buffer {b} B exceeds max_buffer_size {}", limits.max_buffer_size));
            }
        }
        surface_optics::device_capacity(&limits)?;
        if ob_bytes > limits.max_storage_buffer_binding_size as u64 {
            return Err(anyhow!("object table {ob_bytes} B exceeds max_storage_buffer_binding_size"));
        }
        let object_count = objects.len() as u32;
        if object_count.div_ceil(64) > limits.max_compute_workgroups_per_dimension {
            return Err(anyhow!(
                "{object_count} objects need {} cull workgroups, over max_compute_workgroups_per_dimension {} (1-D dispatch)",
                object_count.div_ceil(64),
                limits.max_compute_workgroups_per_dimension
            ));
        }
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4).next_multiple_of(4), usage, mapped_at_creation: false })
        };
        // (STORAGE: the lamp and headlight shadow maps' casters read the city's geometry too, light_shadow.rs)
        // (`--rt-gi`) the arena is the acceleration structures' input too, with the pass only.
        // (`--rt-gi`, `--rt-reflect`, `--glass-rt`, `--rt-shadows`) the traced passes: a device with ray queries and a
        // single-sample target without the debug ids (the city's opaque pass writes their G-buffer).
        let rt_restir_on = rt_features.restir_di && !rt_features.pt_restir_di;
        let rt_gi_or_rc = rt_features.rt_gi || rt_features.radiance_cache || rt_restir_on;
        let rt_refl_on = (rt_features.rt_reflect || rt_features.glass_rt) && !rt_features.pt_specular;
        let rt_shad_on = rt_features.rt_shadows;
        let rt_gi_flag = rt_features.rt_gi || rt_features.path_trace || rt_features.pt_restir_di;
        let rt_refl_flag = rt_refl_on || rt_features.path_trace || rt_features.pt_restir_di;
        // Compact 4 B/px `GSlot::A` + `GSlot::B` for standalone `--radiance-cache` / `--restir-di`
        // AND `--path-trace` / `--realtime-pt` (keeps `--realtime-pt` strictly at 40 B/px across 7 attachments).
        let compact_ab = rt_composite::compact_diffuse_gbuf(rt_gi_flag, rt_refl_flag, rt_features);
        // Car mirrors can use the scene directly without the city-wide
        // reflection pass. The device still has to opt into ray queries.
        let rt_live = (rt_gi_or_rc || rt_refl_on || rt_shad_on || rt_features.car_rt || rt_features.path_trace || rt_features.pt_restir_di || rt_features.sharc) && ctx.ray_query && n == 1 && !init.debug_ids;
        if rt_live && matches!(ctx.info.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12) {
            for (kind, size) in [("vertex", vb_bytes), ("index", ib_bytes)] {
                let cap = limits.max_storage_buffer_binding_size as u64;
                if size > cap {
                    return Err(anyhow!(
                        "query preview {kind} arena ({size} B) exceeds storage binding limit ({cap} B). Retry with --no-ray-query-preview"
                    ));
                }
            }
        }
        let mut arena_usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::STORAGE;
        if rt_live {
            arena_usage |= wgpu::BufferUsages::BLAS_INPUT;
            // A selected mesh can enter the card budget after its CPU source was released.
            if rt_gi::lumen::scene::requested(rt_features) {
                arena_usage |= wgpu::BufferUsages::COPY_SRC;
            }
        }
        let vertex_buf = buffer("vertices", vb_bytes, wgpu::BufferUsages::VERTEX | arena_usage);
        ctx.queue.write_buffer(&vertex_buf, 0, bytemuck::cast_slice(init.vertices));
        let index_buf = buffer("indices", ib_bytes, wgpu::BufferUsages::INDEX | arena_usage);
        ctx.queue.write_buffer(&index_buf, 0, bytemuck::cast_slice(init.indices));
        let model_lods = lod_plan.map(|plan| {
            ctx.queue.write_buffer(&index_buf, u64::from(lod_base) * 4, bytemuck::cast_slice(&plan.indices));
            std::sync::Arc::new(model_lods::ModelLods::new(d, &ctx.queue, &plan))
        });
        let object_buf = buffer("objects", ob_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        ctx.queue.write_buffer(&object_buf, 0, bytemuck::cast_slice(&objects));
        uniform_dump::table("objects", bytemuck::cast_slice(&objects));
        let groups: Vec<GpuLodGroup> = if init.groups.is_empty() { vec![GpuLodGroup::zeroed()] } else { init.groups.to_vec() };
        let group_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lod-groups"),
            contents: bytemuck::cast_slice(&groups),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let bytes = material_bytes(init.materials, if gltf_maps.is_some() { uv_pairs } else { &[] });
        anyhow::ensure!(bytes.len() <= limits.max_storage_buffer_binding_size as usize,
            "materials and UV pairs exceed the GPU storage binding limit");
        uniform_dump::table("materials", &bytes);
        let material_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("materials"),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        // no group has a far cell until `write_hlod_map`; the state starts empty.
        let hlod_map_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hlod-map"),
            contents: bytemuck::cast_slice(&vec![u32::MAX; groups.len()]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let hlod_state_buf = buffer("hlod-state", groups.len() as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let hlod_flags_buf = buffer("hlod-flags", hlod::MAX_CELLS as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        // Opaque list at [0, n), transparent list at [n, 2n); the
        // late opaque list at [2n, 3n) (compacted lists only); with the
        // classes split, the street's early and late lists at [3n, 4n) and
        // [4n, 5n), the landmarks' at [5n, 6n) and [6n, 7n), optional
        // special (structures/tunnels/seabed/house/park_aaa cutouts/station) at [7n, 8n) and [8n, 9n),
        // and optional opaque glass (`CITY_GLASS`) at [9n, 10n) and [10n, 11n).
        // (`VolumeClasses`) then the general class's near early and late lists at [11n, 12n) and
        // [12n, 13n), the street's at [13n, 14n) and [14n, 15n).
        let lists = if volume_classes { 15 } else if glass_active { 11 } else if special_active { 9 } else if classes { 7 } else if ctx.compaction() { 3 } else { 2 };
        let draw_bytes = (object_count.max(1) as u64) * lists * DRAW_ARGS_BYTES;
        let draw_buf = buffer("indirect-draws", draw_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST); // COPY_DST: the count emulation and the bounded lists zero it
        let counter_buf = buffer(
            "draw-counters",
            (city_counts::words(city_counts::on()) * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        // the count emulation (no MULTI_DRAW_INDIRECT_COUNT): its registry and
        // the city's opaque, transparent and late opaque lists (counter words 0, 1, 10).
        let counts = ctx.count_emulation.then(|| counted::Counts::new(d));
        // (with the bounded draws these lists take their bound from the guards instead)
        let main_lists = counts.as_ref().filter(|_| !ctx.bounded_draws).map(|c| {
            let n = object_count.max(1);
            let list = |word: u32, k: u64, floor| counted::List { word, draws: draw_buf.clone(), offset: k * n as u64 * DRAW_ARGS_BYTES, stride: DRAW_ARGS_BYTES, max: n, floor };
            // the late opaque list never under the opaque one's bound: after a fast turn, or
            // with the visibility flags cleared, every visible object can be late.
            let mut l = vec![list(0, 0, None), list(1, 1, None), list(10, 2, Some(0))];
            if classes {
                // the street's and the landmarks' early and late lists (each late one floored as the general one)
                l.extend([list(CLASS_WORD, 3, None), list(CLASS_WORD + 1, 4, Some(3)), list(CLASS_WORD + 2, 5, None), list(CLASS_WORD + 3, 6, Some(5))]);
                if special_active || glass_active || volume_classes {
                    l.extend([list(CLASS_WORD + 4, 7, None), list(CLASS_WORD + 5, 8, Some(7))]);
                }
                if glass_active || volume_classes {
                    l.extend([list(CLASS_WORD + 6, 9, None), list(CLASS_WORD + 7, 10, Some(9))]);
                }
                if volume_classes {
                    // (each list's index is 3 + its word - CLASS_WORD, as the draws find it)
                    l.extend([list(NEAR_WORD, 11, None), list(NEAR_WORD + 1, 12, Some(11)), list(NEAR_WORD + 2, 13, None), list(NEAR_WORD + 3, 14, Some(13))]);
                }
            }
            c.register("city", &counter_buf, l)
        });
        let cull_params_buf = buffer("cull-params", std::mem::size_of::<CullParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ray_models = rt_live.then(rt_scene::traced_model_ranges);
        let mut ray_sources = (rt_live && clusters.as_ref().is_some_and(|m| m.page_report.nanite_lod))
            .then(rt_scene::nanite::Sources::default);
        let source_clip = capture_secondary && ctx.bounded_draws && model_lods.is_none();
        let cluster_views = clusters.as_ref().and_then(|mesh| {
            let mut seen = Vec::new();
            let materials = source_clip.then_some(init.materials);
            cluster_geometry::shared::views::table_with_sources(d, mesh, init.objects, ctx.bounded_draws, materials, |id, object, leaves| {
                if let (Some(rays), Some(models)) = (&mut ray_sources, &ray_models) {
                    // Only a fully covered range overrides the ordinary ray source.
                    let _ = rays.add(id, object, leaves, init.indices, models, &mut seen);
                }
            })
        });
        let cluster_draw = clusters.map(|c| {
                let arena = virtual_plan.map(|p| p.bind(&vertex_buf, &index_buf, &draw_buf));
                let slots = if arena.is_some() { cluster_draw::arena::SLOTS } else { 32 };
                cluster_draw::ClusterDraw::new_with_clip(ctx, c, &object_buf, &cull_params_buf,
                    &counter_buf, slots, 4, 1.0, counts.as_ref(), arena, Some(init), capture_secondary)
            })
            .transpose()?;
        if let Some(lists) = &main_lists && cluster_draw.as_ref().is_some_and(|c| c.raster.is_some()) {
            lists.guard_camera_turns();
        }
        if let (Some(draw), Some(views)) = (&cluster_draw, &cluster_views) {
            draw.attach_secondary_views(views);
        }
        let frame_buf = buffer("frame", std::mem::size_of::<FrameUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);

        // Kit maps: three 2D arrays, one layer per map source, filled by upload_kit.
        let (res, layers) = if init.kit_layers > 0 { (init.kit_res.max(1), init.kit_layers) } else { (1, 1) };
        let (albedo_tex, ab) = texture_array(ctx, "kit-albedo", wgpu::TextureFormat::Rgba8UnormSrgb, res, layers);
        let (normal_tex, nb) = texture_array(ctx, "kit-normal", wgpu::TextureFormat::Rgba8Unorm, res, layers);
        let (orm_tex, mb) = texture_array(ctx, "kit-orm", wgpu::TextureFormat::Rgba8Unorm, res, layers);
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("kit-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let cull_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cull.wgsl"),
            // + the pyramid test
            source: wgpu::ShaderSource::Wgsl(city_cull_source(cluster_draw.is_some(), virtual_plan.is_some()).into()),
        });
        let lab_cull = lab::enabled().then_some((cluster_draw.is_some(), virtual_plan.is_some()));
        let occlusion_gpu = occlusion::OcclusionGpu::new(d, object_count, init.sample_count); // occlusion
        // Only compile the monolithic `draw.wgsl` uber-module when needed (no city-class split
        // or `debug_ids`), skipping ~12-28 s of unused Metal compilation even when RT is active.
        let need_uber = !classes || init.debug_ids;
        let uber_module = need_uber.then(|| {
            let raw_src = look::with_shader_features(city_features, || look::city_material_source(init.materials, 0, false));
            let src = if rt_live {
                rt_composite::ensure_rt_gbuf_wgsl(raw_src, rt_features.rt_gi, rt_refl_on, rt_shad_on)
            } else {
                raw_src
            };
            let src = if cluster_draw.as_ref().and_then(|c| c.material_layout()).is_some() {
                cluster_draw::raster::ownership::camera_source(src)
            } else { src };
            let t0 = std::time::Instant::now();
            let m = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("draw.wgsl"),
                source: wgpu::ShaderSource::Wgsl(src.as_str().into()), // draw.wgsl + look_*.wgsl
            });
            (src, t0, m)
        });

        let buf_entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let cs = wgpu::ShaderStages::COMPUTE;
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let mut cull_entries = vec![
                buf_entry(0, cs, wgpu::BufferBindingType::Uniform),
                buf_entry(1, cs, storage(true)),
                buf_entry(2, cs, storage(false)),
                buf_entry(3, cs, storage(false)),
                buf_entry(4, cs, storage(false)),
                buf_entry(5, cs, storage(false)), // visible last frame
                buf_entry(6, cs, storage(true)),  // per group its far cell
                buf_entry(7, cs, storage(false)), // per group the far layer's state
                buf_entry(8, cs, storage(true)),  // per cell its residency
                buf_entry(9, cs, storage(true)),  // the materials (the city's classes)
                buf_entry(10, cs, wgpu::BufferBindingType::Uniform), // the look (`VolumeClasses`: the active volumes' count)
                buf_entry(11, cs, storage(true)), // the active interior volumes (`VolumeClasses`)
        ];
        if model_lods.is_some() {
            cull_entries.push(buf_entry(model_lods::CULL_BINDING, cs, storage(false)));
        }
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cull-bgl"),
            entries: &cluster_draw::layout_entries(&cull_entries, cluster_draw.as_ref()),
        });
        let cull_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull-layout"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let compute = |entry: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&cull_layout),
                module: &cull_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let lod_pipeline = compute("lod");
        let cull_pipeline = compute("cull");
        // the late cull also binds the pyramid (group 1).
        let late_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull-late-layout"),
            bind_group_layouts: &[Some(&cull_bgl), Some(&occlusion_gpu.late_bgl)],
            immediate_size: 0,
        });
        let late_pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull_late"),
            layout: Some(&late_layout),
            module: &cull_module,
            entry_point: Some("cull_late"),
            compilation_options: Default::default(),
            cache: None,
        });

        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fs,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        // The vertex stage reads UV0 material tags for city surfaces and
        // mapped glTF finishes. Palace leaf drift also reads its own tag.
        let sf = look::shader_features();
        let vertex_material = sf.supermarket || sf.park_aaa || sf.uv0_maps || gltf_maps.is_some() || window_joinery::on()
            || eo_landmarks::palace::cinematic();
        window_joinery::VERTEX_READS.store(vertex_material, std::sync::atomic::Ordering::Relaxed);
        let materials_vis = if vertex_material { vf } else { fs };
        let mut draw_entries = vec![
                buf_entry(0, vf, wgpu::BufferBindingType::Uniform),
                buf_entry(1, vf, storage(true)),
                buf_entry(2, materials_vis, storage(true)),
                tex_entry(3),
                tex_entry(4),
                wgpu::BindGroupLayoutEntry { visibility: vf, ..tex_entry(5) },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                // the street's scanned sets and their sampler.
                tex_entry(7),
                tex_entry(8),
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                // appearance per LOD group, weathering per Blender building, facade-detail-v1.
                buf_entry(10, fs, storage(true)),
                buf_entry(11, vf, storage(true)), // regional kit vertices read metre UV0
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 13, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                // the scene probe (6 faces, 2D array) and its sampler.
                tex_entry(14),
                wgpu::BindGroupLayoutEntry { binding: 15, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                buf_entry(16, fs, storage(true)), // the probe's irradiance SH9
                // material arrays, sampler, tables, decal arrays, decal grid and records.
                tex_entry(17),
                tex_entry(18),
                tex_entry(19),
                wgpu::BindGroupLayoutEntry { binding: 20, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                buf_entry(21, fs, storage(!virtual_texture::enabled())),
                buf_entry(22, fs, storage(true)),
                tex_entry(23),
                tex_entry(24),
                tex_entry(25),
                buf_entry(26, fs, storage(true)),
                buf_entry(27, fs, storage(true)),
                // the shop signs' lettering (stage S1, sign_letters.rs; draw.wgsl `sgn_atlas`).
                tex_entry(28),
                // the open ground's colour from the aerial survey (aerial_ground.rs; draw.wgsl `hm_tex`).
                wgpu::BindGroupLayoutEntry {
                    binding: 29,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                // 24-room interior parallax texture array (rooms.rs; rooms.wgsl `rm_atlas`).
                tex_entry(30),
                // the rear yards' ground classes (`--yard-detail`, yards.rs; yards.wgsl `yd_map`).
                buf_entry(31, fs, storage(true)),
                // per-vertex streetscape layout semantics (`--streetscape-look`, street.rs; draw.wgsl `street_sem`).
                buf_entry(32, wgpu::ShaderStages::VERTEX, storage(true)),
                // 24-room linear NRD interior texture array (`--hybrid-rooms`, rooms.rs; rooms.wgsl `rm_atlas_nrd`).
                tex_entry(37),
        ];
        let park_margins = if look::shader_features().park_margins {
            draw_entries.extend([
                wgpu::BindGroupLayoutEntry { ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, ..tex_entry(33) },
                buf_entry(34, fs, wgpu::BufferBindingType::Uniform),
            ]);
            let (width, height, pixels, transform) = field.map_or((1, 1, &[255u8; 4][..], [0.0; 4]),
                |f| (f.width, f.height, f.rgba.as_slice(), f.transform()));
            anyhow::ensure!(width.max(height) <= limits.max_texture_dimension_2d, "park margin map exceeds adapter texture size");
            let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
            let tex = d.create_texture(&wgpu::TextureDescriptor { label: Some("park-soil-margins"),
                size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
            ctx.queue.write_texture(tex.as_image_copy(), pixels, wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some(width * 4), rows_per_image: Some(height) }, size);
            let coordinates = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("park-margin-transform"), contents: bytemuck::bytes_of(&transform), usage: wgpu::BufferUsages::UNIFORM });
            Some((tex.create_view(&Default::default()), coordinates))
        } else { None };
        let park_aerial = if look::shader_features().park_aerial_ground {
            draw_entries.extend([
                wgpu::BindGroupLayoutEntry { ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, ..tex_entry(35) },
                buf_entry(36, fs, wgpu::BufferBindingType::Uniform),
            ]);
            Some(park_aerial::upload(ctx, survey)?)
        } else { None };
        // (`--park-aaa-assets`) the true-4K park PBR arrays, bindings 38-40 (1 x 1 stand-ins until attached).
        let park_pbr4k = sf.park_aaa.then(|| {
            draw_entries.extend([tex_entry(38), tex_entry(39), tex_entry(40)]);
            park_pbr4k::ParkPbr4kGpu::placeholder(d)
        });
        // (`--subway-art`) the station's signs and posters, binding 41 (draw.wgsl `st_signs`): the
        // park's arrays hold 38-40, and the two can be on together.
        let (station_signs, station_signs_bytes) = if look::shader_features().station {
            draw_entries.push(tex_entry(41));
            let (tex, view, b) = station::upload_signs(ctx);
            (Some((tex, view)), b)
        } else {
            (None, 0)
        };
        let station_signs_view = station_signs.as_ref().map(|(_, v)| v);
        if gltf_maps.is_some() {
            draw_entries.push(tex_entry(42));
        }
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("draw-bgl"), entries: &draw_entries });
        // the JS street scans' sampler (`configureSurfaceTexture`: repeat, trilinear, anisotropy 8).
        let street_sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("street-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            // (`--no-street-sharp`: 8, as the JS port's) 16, as the CC0 sets'
            anisotropy_clamp: street_render::street_anisotropy(),
            ..Default::default()
        });
        let (street_albedo, _) = texture_array(ctx, "street-albedo", wgpu::TextureFormat::Rgba8UnormSrgb, 1, 2);
        let (street_nra, _) = texture_array(ctx, "street-nra", wgpu::TextureFormat::Rgba8Unorm, 1, 2);
        // appearance per LOD group, weathering per Blender building (the leading kind-0 groups).
        let authored_groups = init.groups.iter().take_while(|g| g.kind == 0).count() as u32;
        let facade_gpu = facade::FacadeGpu::new(d, &ctx.queue, groups.len() as u32, authored_groups);
        // the light rig, sky, shadows and post (bind group 1 of the city pipelines).
        let capture = SourceCapture(source_clip && cluster_views.is_some());
        let mut look_gpu = look::LookGpu::new_with_views(
            d,
            look::LookInit {
                object_buf: &object_buf,
                group_buf: &group_buf,
                object_count,
                compact: ctx.compaction(),
                counts: counts.clone(),
                bounded: ctx.bounded_draws,
                output_format: init.color_format,
                sample_count: init.sample_count,
                debug_ids: init.debug_ids,
                vertex_stride: std::mem::size_of::<Vertex>() as u64,
            },
            cluster_views.as_ref().filter(|_| model_lods.is_none()),
            capture,
            light_samples::lamp_receivers::allocate(ctx),
            if sf.sun_cutout_shadows && sf.uv0_maps && sf.park_aaa {
                let ids = look::shadow_cutouts::layers(init.materials, init.kit_layers);
                (!ids.is_empty()).then_some(look::shadow_cutouts::Maps {
                    materials: &material_buf, albedo: &albedo_tex, sampler: &sampler, layers: ids,
                    uv_pairs: if gltf_maps.is_some() { uv_pairs.len() as u32 } else { 0 },
                })
            } else { None },
        );
        if let Some(m) = &model_lods {
            look_gpu.attach_model_lods(d, &object_buf, &group_buf, m.clone());
        }
        if city_features.pbr.has(brdf::PbrFeatures::LIGHTING) {
            let mut sources = look_gpu.pbr_sources.lock().unwrap();
            sources.register(init.materials);
            sources.ingest(init.objects, init.vertices, init.indices, 0, 0);
        }
        let mut cull_binds = vec![
                wgpu::BindGroupEntry { binding: 0, resource: cull_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: object_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: draw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: counter_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: group_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: occlusion_gpu.vis_buf.as_entire_binding() }, // occlusion
                wgpu::BindGroupEntry { binding: 6, resource: hlod_map_buf.as_entire_binding() },          // hlod
                wgpu::BindGroupEntry { binding: 7, resource: hlod_state_buf.as_entire_binding() },        // hlod
                wgpu::BindGroupEntry { binding: 8, resource: hlod_flags_buf.as_entire_binding() },        // hlod
                wgpu::BindGroupEntry { binding: 9, resource: material_buf.as_entire_binding() },          // the city's classes
                wgpu::BindGroupEntry { binding: 10, resource: look_gpu.look_buffer().as_entire_binding() }, // `VolumeClasses`
                wgpu::BindGroupEntry { binding: 11, resource: look_gpu.interior_volumes_buffer().as_entire_binding() }, // `VolumeClasses`
        ];
        if let Some(m) = &model_lods {
            cull_binds.push(wgpu::BindGroupEntry { binding: model_lods::CULL_BINDING, resource: m.buf.as_entire_binding() });
        }
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull-bg"),
            layout: &cull_bgl,
            entries: &cluster_draw::bind_entries(&cull_binds, cluster_draw.as_ref()),
        });
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("draw-layout"),
            bind_group_layouts: &[Some(&draw_bgl), Some(look_gpu.main_bind_group_layout())],
            immediate_size: 0,
        });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 16, shader_location: 2 },
        ];
        if let Some(raster) = cluster_draw.as_ref().and_then(|c| c.raster.as_ref()) {
            let src = look::with_shader_features(city_features, || look::city_material_source(init.materials, 0, false));
            raster.install(d, &draw_bgl, look_gpu.main_bind_group_layout(), &src, &attrs);
        }
        // (`EO_LIVE_GAME=1`) the recipe is also how a watched source rebuilds the classes.
        let strip_frag_ssr_rt = rt_live && rt_refl_on && !crate::light_balance::enabled();
        let mut rt_targets = rt_composite::gbuffer_layout_full(rt_gi_or_rc || rt_features.path_trace || rt_features.pt_restir_di, rt_refl_flag, rt_shad_on, compact_ab, rt_features.pt_restir_di).into_iter().map(|(_, format)| format).collect::<Vec<_>>();
        // (`--vt-visible-feedback`) settled before any pipeline of the G-buffer pass is made
        let vt_visible = rt_live && virtual_texture::visible::admit(&limits, &rt_targets);
        anyhow::ensure!(!vt_visible || !city_probe::enabled(),
            "EO_LAB_CITY_PROBE measures the page counts made in the shaders: use --no-vt-visible-feedback");
        if vt_visible { rt_targets.push(virtual_texture::visible::FORMAT); }
        let shaded_builder = if classes && rt_live && init.sample_count == 1 && !init.debug_ids
            && ctx.info.backend == wgpu::Backend::Metal
            && cluster_draw.as_ref().and_then(|c| c.material_layout()).is_some()
        {
            city_probe::shaded::Builder::new(d, &rt_targets)
        } else { None };
        let city_solid = (city_solid::on() && rt_live && classes && init.sample_count == 1 && !init.debug_ids).then(city_solid::Pairs::default);
        let city_recipe = live_game::CityRecipe {
            layout: draw_layout.clone(),
            visibility_layout: cluster_draw.as_ref().and_then(|c| c.material_layout()).map(|ownership| {
                d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Opaque city with Nanite identity"),
                    bind_group_layouts: &[Some(&draw_bgl), Some(look_gpu.main_bind_group_layout()), Some(ownership)],
                    immediate_size: 0,
                })
            }),
            sample_count: init.sample_count,
            debug_ids: init.debug_ids,
            rt_targets,
            // The one shader of a city without classes keeps its counters.
            requests: vt_visible.then_some(classes),
            solid: city_solid.clone(),
            features: city_features,
            street_gltf: city_features.pbr.has(brdf::PbrFeatures::MAPS)
                && live_game::street_uses_gltf(init.objects, init.materials),
            glass_active,
            special_active,
            volume_classes,
            rt_live,
            rt_gi: rt_features.rt_gi,
            rt_refl_on,
            rt_shad_on,
            strip_frag_ssr_rt,
            glass_pairs: Default::default(),
        };
        let glass_pairs = city_recipe.glass_pairs.clone();
        let city_recipe = std::sync::Arc::new(city_recipe);
        let make_with_layout = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, label: &str, blend: bool, rt: bool| city_recipe.pipeline(d, layout, module, label, blend, rt);
        let make_with = |module: &wgpu::ShaderModule, label: &str, blend: bool, rt: bool| {
            let layout = if blend { &draw_layout } else { city_recipe.visibility_layout.as_ref().unwrap_or(&draw_layout) };
            make_with_layout(layout, module, label, blend, rt)
        };
        // (`--rt-gi`, `--rt-reflect`, `--glass-rt`) build the traced scene's GPU shell early so
        // `draw-blend-rt` can be queued onto `pipeline_threads` workers before the opaque classes;
        // the static cells are populated below while the workers compile the heaviest pipelines.
        let mut rt_scene = rt_live.then(|| {
            let rt_albedo_view = array_view(&albedo_tex);
            let mut s = rt_scene::RtScene::new_city(
                d,
                &ctx.queue,
                rt_scene::RtSceneInit {
                    vertex_buf: &vertex_buf,
                    index_buf: &index_buf,
                    material_buf: &material_buf,
                    look_buf: look_gpu.look_buffer(),
                    kit_albedo_view: Some(&rt_albedo_view),
                    kit_orm_view: Some(&array_view(&orm_tex)),
                    kit_normal_view: Some(&array_view(&normal_tex)),
                    kit_layers: init.kit_layers,
                },
                Some(look_gpu.sky.cloud_refl_view()),
                rigid_vegetation::grove::enabled()
                    && init.objects.iter().any(rigid_vegetation::grove::is_source),
            );
            let (rt_local_on, dyn_lights_on) =
                rt_dynamic_lights::scene_light_inputs(look_gpu.options.rt_local_lights, rt_features);
            s.bind_local_lights_with_dynamic(look_gpu.sky.lights_buffer(), look_gpu.sky.light_count_buffer(), rt_local_on, dyn_lights_on);
            s.bind_interior_volumes(look_gpu.interior_volumes_buffer());
            if rt_shad_on {
                // Every-frame dynamic TLAS rebuild so primary RT shadows track rolling wheels and walking feet with zero lag.
                s.set_dyn_tlas_min_gap(1);
            }
            s
        });
        // Always build the slim Group 0 layout for `draw-blend-rt` (omits opaque-terrain-only
        // `yd_map` binding 31, park-ground bindings 33..=36 and the true-4K park arrays 38..=40)
        // so combined with `city_blend_bgl` (binding 5 `rt_mats` COMPUTE-only), Group 0 (10) +
        // Group 1 (10 with lamp diagnostics) + Group 2 (<=9 with the packed interior)
        // stay within Metal's 29 fragment buffers, including the acceleration structure.
        let needs_slim_blend_rt = rt_scene.is_some() && rt_features.glass_rt;
        let blend_rt_draw_bgl = needs_slim_blend_rt.then(|| {
            let slim_entries: Vec<_> = draw_entries
                .iter()
                .copied()
                .filter(|e| e.binding != 31 && !(33..=36).contains(&e.binding) && !(38..=40).contains(&e.binding))
                .collect();
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("draw-blend-rt-bgl"),
                entries: &slim_entries,
            })
        });
        // (`--glass-reproject`) group 3 of `draw-blend-rt`: the panes' mirror-image distances
        let glass_hit_bgl = (rt_scene.is_some() && rt_features.glass_rt && rt_features.glass_reproject).then(|| {
            let front = rt_scene::lumen_evidence::enabled()
                && rt_scene::lumen_evidence::front::supported(d.features(), blend_features);
            let history = sky::glass_history::Mode::select(d.features(), blend_features);
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("glass-hit-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: history.writer_type(),
                        count: None,
                    },
                    // the scene's depth (read-only in the glass's pass): a pane behind it writes nothing
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                        count: None,
                    },
                    rt_scene::lumen_evidence::front::entry(),
                ][..2 + usize::from(front)],
            });
            (layout, front)
        });
        // Longest-compile-first pipeline submission (`pipeline_threads::defer`): `draw-blend-rt`,
        // `draw-blend`, and `probe-draw` are the heaviest Metal compiles (~26–35 s cold), so queue
        // them onto workers immediately before the 14 opaque class pipelines to avoid 7–9 s queue tail.
        let blend_rt_layout = rt_scene.as_ref().filter(|_| rt_features.glass_rt).map(|scene| {
            let group0_bgl = blend_rt_draw_bgl.as_ref().unwrap_or(&draw_bgl);
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("draw-blend-rt-layout"),
                bind_group_layouts: &[Some(group0_bgl), Some(look_gpu.main_bind_group_layout()), Some(scene.city_blend_bind_group_layout()), glass_hit_bgl.as_ref().map(|(layout, _)| layout)],
                immediate_size: 0,
            })
        });
        let blend_rt = blend_rt_layout.map(|l| (l, blend_rt_draw_bgl.is_some()));
        let (blend_rt_pipeline, blend_pipeline) = city_recipe.blend(d, blend_features, blend_rt.as_ref().map(|(l, strip)| (l, *strip)));
        // the scene probe (its face pass draws with a lean probe-specialized city shader).
        let probe_t0 = std::time::Instant::now();
        let probe_flags = city_features.pbr.has(brdf::PbrFeatures::MAPS)
            .then(|| init.materials.iter().fold(0, |bits, m| bits | m.flags));
        let probe_draw_src = look::with_shader_features(city_features, || look::city_material_probe(probe_flags));
        let probe_draw_module = pipeline_threads::module(d, Some("draw-probe.wgsl"), &probe_draw_src);
        let lab_probe_face: Option<probe::LabFace> = lab::enabled().then(|| (city_features, draw_layout.clone(), std::mem::size_of::<Vertex>() as u64, attrs.to_vec(), probe_flags));
        let probe_init = probe::ProbeInit {
            object_buf: &object_buf,
            group_buf: &group_buf,
            object_count,
            look_buf: look_gpu.look_buffer(),
            draw_module: &probe_draw_module,
            draw_layout: &draw_layout,
            vertex_stride: std::mem::size_of::<Vertex>() as u64,
            attrs: &attrs,
            hdr_format: look::HDR_FORMAT,
            depth_format: DEPTH_FORMAT,
            bounded: ctx.bounded_draws,
        };
        let mut probe_gpu = probe::ProbeGpu::new_with_views(d, &probe_init, cluster_views.as_ref(), capture);
        // (a lab) the other face shader too, for `quiet_probe_faces` to pick
        if lab::enabled() {
            let src = look::with_shader_features(city_features, || look::city_material_probe_variant(probe_flags, !quiet_probe_faces::on()));
            probe_gpu.set_other_face(d, &probe_init, &pipeline_threads::module(d, Some("draw-probe.wgsl"), &src));
        }
        perf_log::log_shader("probe-draw", &probe_draw_src, probe_t0.elapsed().as_secs_f64() * 1e3);
        // (the bounded draws: the single probe's faces take their bounds from its
        // count pass; the probe grid, which draws its faces through this list and
        // has no count pass, puts it in the emulation when attached)
        if let Some(c) = counts.as_ref().filter(|_| !ctx.bounded_draws) {
            probe_gpu.register_counts(c);
        }
        let opaque_pipeline = (!classes || init.debug_ids).then(|| {
            let (draw_src, draw_t0, draw_module) = uber_module.as_ref().expect("uber_module built when needed");
            let pipe = make_with(draw_module, "draw-opaque", false, false);
            perf_log::log_shader("draw-opaque", draw_src, draw_t0.elapsed().as_secs_f64() * 1e3);
            pipe
        });
        // (`CityClasses`) one opaque pipeline a class, each with the others' surfaces compiled out
        // (and when `rt_live`, matching G-buffer `fs_rtg` pipelines from the same modules),
        // ordered longest-compile-first (landmark -> special -> glass -> general -> street).
        let (class_pipelines, class_rt_pipelines) = if classes {
            let (std_cp, rt_cp) = city_recipe.classes(d, init.materials, shaded_builder.as_ref());
            (Some(std_cp), rt_cp)
        } else {
            (None, None)
        };
        let opaque_rt_pipeline = (rt_live && !classes).then(|| {
            let (draw_src, _, draw_module) = uber_module.as_ref().expect("uber_module built when !classes");
            let rt0 = std::time::Instant::now();
            let pipe = make_with(draw_module, "draw-opaque-rt", false, true);
            perf_log::log_shader("draw-opaque-rt", draw_src, rt0.elapsed().as_secs_f64() * 1e3);
            pipe
        });
        // one bind group per probe front cube, both made now.
        let cc0_gpu = cc0::Cc0Gpu::new(d); // placeholders until attached
        // the shop signs' words (stage S1): drawn with `--facade-clutter` (waits for the worker), else a stand-in.
        let sign_gpu = sign_letters::SignLettersGpu::new(d, &ctx.queue);
        let aerial_gpu = aerial_ground::AerialGround::new(d, &ctx.queue); // (`--no-aerial-ground`)
        // 24-room interior parallax texture array (rooms.rs; dual BC7 with `--hybrid-rooms`, stand-in when `--no-room-atlas`).
        let rooms_gpu = rooms::RoomsGpu::new(d, &ctx.queue);
        let hybrid_rooms = ((rt_features.hybrid_rooms || hybrid_rooms::enabled()) && !init.debug_ids).then(|| {
            hybrid_rooms::HybridRoomsGpu::new(
                d,
                &ctx.queue,
                &draw_bgl,
                look_gpu.main_bind_group_layout(),
                &occlusion_gpu.late_bgl,
                look::HDR_FORMAT,
                init.sample_count,
                None,
            )
        });
        let yard_gpu = yards::YardGroundGpu::new(d); // the rear yards' ground (`--yard-detail`)
        let street_sem_gpu = street::StreetSemGpu::new(d); // per-vertex streetscape semantics (`--streetscape-look`)
        let draw_bg = [0, 1].map(|f| make_draw_bg(d, &draw_bgl, &frame_buf, &object_buf, &material_buf, [&albedo_tex, &normal_tex, &orm_tex], &sampler, [&street_albedo, &street_nra], &street_sampler, &facade_gpu, &probe_gpu.cube_views[f], &probe_gpu.sampler, &probe_gpu.lobe_buf, &cc0_gpu, None, &sign_gpu.view, &aerial_gpu.view, &rooms_gpu.view, rooms_gpu.nrd_view(), Some(&yard_gpu.buf), street_sem_gpu.buffer(), park_margins.as_ref(), park_aerial.as_ref(), park_pbr4k.as_ref(), station_signs_view, gltf_maps.as_ref()));
        let probe_bg = [0, 1].map(|f| make_draw_bg(d, &draw_bgl, &probe_gpu.frame_buf, &object_buf, &material_buf, [&albedo_tex, &normal_tex, &orm_tex], &sampler, [&street_albedo, &street_nra], &street_sampler, &facade_gpu, &probe_gpu.cube_views[f], &probe_gpu.sampler, &probe_gpu.lobe_buf, &cc0_gpu, None, &sign_gpu.view, &aerial_gpu.view, &rooms_gpu.view, rooms_gpu.nrd_view(), Some(&yard_gpu.buf), street_sem_gpu.buffer(), park_margins.as_ref(), park_aerial.as_ref(), park_pbr4k.as_ref(), station_signs_view, gltf_maps.as_ref()));
        // (`--npc-hero`) the hero probe, made only with it.
        let (hero_probe, hero_probe_draw_bgs) = if people_hero::hero_features().hero_probe {
            let hp = people_hero_probe::HeroProbeGpu::new(
                d,
                &people_hero_probe::HeroProbeInit {
                    objects: &object_buf,
                    groups: &group_buf,
                    object_count,
                    look_buf: look_gpu.look_buffer(),
                    draw_module: &probe_draw_module,
                    draw_layout: &draw_layout,
                    vertex_stride: std::mem::size_of::<Vertex>() as u64,
                    attrs: &attrs,
                    depth_format: DEPTH_FORMAT,
                },
            );
            let bgs = [0, 1].map(|f| {
                std::array::from_fn(|face| {
                    make_draw_bg(d, &draw_bgl, &hp.frame_bufs[face], &object_buf, &material_buf, [&albedo_tex, &normal_tex, &orm_tex], &sampler, [&street_albedo, &street_nra], &street_sampler, &facade_gpu, &probe_gpu.cube_views[f], &probe_gpu.sampler, &probe_gpu.lobe_buf, &cc0_gpu, None, &sign_gpu.view, &aerial_gpu.view, &rooms_gpu.view, rooms_gpu.nrd_view(), Some(&yard_gpu.buf), street_sem_gpu.buffer(), park_margins.as_ref(), park_aerial.as_ref(), park_pbr4k.as_ref(), station_signs_view, gltf_maps.as_ref())
                })
            });
            (Some(hp), Some(std::sync::Mutex::new(bgs)))
        } else {
            (None, None)
        };
        let hero_probe_bytes = hero_probe.as_ref().map_or(0, |p| p.bytes);

        let mut bytes = GpuBytes {
            vertex: vb_bytes,
            index: ib_bytes,
            objects: ob_bytes,
            draws: draw_bytes + (COUNTER_WORDS * 4) as u64 + occlusion_gpu.vis_buf.size(), // + per-object flags
            materials: material_buf.size(),
            groups: std::mem::size_of_val(groups.as_slice()) as u64 + hlod_map_buf.size() + hlod_state_buf.size() + hlod_flags_buf.size(), // + the far layer's per-group words
            textures: ab + nb + mb + look_gpu.bytes + facade_gpu.bytes + probe_gpu.bytes + hero_probe_bytes + sign_gpu.bytes + aerial_gpu.bytes + rooms_gpu.bytes + field.map_or(0, |f| f.rgba.len() as u64) + hybrid_rooms.as_ref().map_or(0, |h| h.bytes) + station_signs_bytes + gltf_maps.as_ref().map_or(0, gltf_map_bytes), // shadow map, shadow lists, uniforms; ages, weather; hero probe, signs, aerial ground, room atlas, park margins, Tier A rooms & station signs
        };
        if let Some(c) = &cluster_draw {
            let s = c.stats();
            let index_bytes = s.pinned_index_bytes + u64::from(s.slots) * cluster_geometry::PAGE_INDICES as u64 * 4;
            bytes.index += index_bytes;
            bytes.draws += cluster_views.as_ref().map_or(0, wgpu::Buffer::size);
            // The two shared arena extensions are already in vb_bytes/ib_bytes.
            bytes.draws += s.buffer_bytes - index_bytes - s.vertex_capacity_bytes - s.assembled_index_bytes;
        }
        // Populate the traced scene's static cells and far boxes while pipeline workers compile.
        if let Some(s) = &mut rt_scene {
            let rt_objs = rt_static_objects(init.objects, init.materials);
            // (`--rt-near-streets`) each street tile's far strips their own source, hidden where its near pack is traced
            let near_streets = street_render::rt_near_streets();
            let mut cells = rt_scene::static_cells_ranges_export(&rt_objs, init.indices, vertex_capacity, ray_models.as_deref().unwrap_or_default(), near_streets, ray_sources.as_ref());
            s.register_authored_geometry(&mut cells, init.indices, init.materials);
            s.register_nanite_cards(ray_sources.as_ref(), &rt_objs, &cells);
            eprintln!("rt: scene on ({} static cells, {} triangles; near streets {}; {:?})", cells.len(), cells.iter().flat_map(|c| &c.1).map(|g| g.index_count as u64 / 3).sum::<u64>(), if near_streets { "traced" } else { "not traced (--no-rt-near-streets)" }, s.config);
            let owners = if rt_features.rt_gi && !rt_features.path_trace
                && rt_gi::lumen_screen_probes_enabled() && rt_gi::lumen_probe_visibility_enabled() {
                s.initial_history(init.objects, &object_buf)
            } else {
                None
            };
            for (k, g, mn, mx) in cells {
                let plan = s.prepare_cards(k, &g, mn, mx, rt_gi::lumen::scene::source::Source {
                    vertices: init.vertices, indices: init.indices, vertex_at: 0, index_at: 0,
                });
                s.add_registered(k, g, mn, mx, plan, owners.as_ref().and_then(|a| a.for_key(k)));
            }
            s.sync_far_boxes(init.objects, init.indices, vertex_capacity);
            s.register_static_card_ranges(init.indices);
        }
        let blend_rt_draw_bg = blend_rt_draw_bgl.as_ref().map(|bgl| {
            std::sync::Mutex::new([0, 1].map(|f| {
                make_draw_bg(
                    d,
                    bgl,
                    &frame_buf,
                    &object_buf,
                    &material_buf,
                    [&albedo_tex, &normal_tex, &orm_tex],
                    &sampler,
                    [&street_albedo, &street_nra],
                    &street_sampler,
                    &facade_gpu,
                    &probe_gpu.cube_views[f],
                    &probe_gpu.sampler,
                    &probe_gpu.lobe_buf,
                    &cc0_gpu, None,
                    &sign_gpu.view,
                    &aerial_gpu.view,
                    &rooms_gpu.view,
                    rooms_gpu.nrd_view(),
                    None,
                    street_sem_gpu.buffer(),
                    None,
                    None,
                    None,
                    station_signs_view,
                    gltf_maps.as_ref(),
                )
            }))
        });
        let radiance_cache = rt_scene.as_ref().filter(|_| rt_features.radiance_cache).map(|s| {
            let rc = radiance_cache::RadianceCache::new(d, s);
            bytes.textures += rc.target_bytes();
            eprintln!("radiance-cache: on ({:.1} MB, {:?})", rc.target_bytes() as f64 / 1e6, rc.config);
            rc
        });
        let restir_di = rt_scene.as_ref().filter(|_| rt_restir_on && ctx.ray_query).map(|s| {
            let r = restir_di::RestirDi::new_with_sky(d, 1, 1, s, Some(&look_gpu.sky.uniform));
            eprintln!("restir-di: on (half-res stochastic many-light shadowing)");
            std::sync::Mutex::new(RestirState {
                pass: r,
                device: d.clone(),
                prev_vp: glam::Mat4::IDENTITY.to_cols_array_2d(),
                frame_idx: 0,
            })
        });
        let rc_bgl = radiance_cache.as_ref().map(|rc| rc.sample_bind_group_layout());
        let rt_sharc = rt_scene.as_ref().filter(|_| rt_features.sharc).map(|s| {
            let sh = rt_sharc::RtSharc::new(d, &ctx.queue, s);
            bytes.textures += sh.target_bytes();
            eprintln!("rt-sharc: on ({:.1} MB, {:?})", sh.target_bytes() as f64 / 1e6, sh.config);
            sh
        });
        let sharc_bgl = rt_sharc.as_ref().map(|sh| sh.sample_bind_group_layout());
        let rt_restir_di = rt_scene.as_ref().filter(|_| rt_features.pt_restir_di).map(|s| {
            let di = rt_restir_di::RtRestirDi::new(d, &ctx.queue, s, rt_features.pt_reference);
            eprintln!("rt-restir-di: on ({:?})", di.config);
            di
        });
        let rt_composite = rt_scene.as_ref().map(|_| {
            rt_composite::RtComposite::new_with_interiors_and_rc(
                d,
                &ctx.queue,
                look_gpu.look_buffer(),
                Some(look_gpu.interior_volumes_buffer()),
                rc_bgl,
                rt_features.rt_gi || rt_features.path_trace || rt_features.pt_restir_di,
                rt_refl_on || rt_features.path_trace || rt_features.pt_restir_di,
                rt_shad_on,
            )
        });
        let rt_gi = rt_scene.as_ref().filter(|_| rt_features.rt_gi && !rt_features.path_trace).map(|s| {
            let r = rt_gi::RtGi::new_with_radiance_cache(d, &ctx.queue, s, rc_bgl);
            eprintln!("rt-gi: on (radiance_cache={}, screen_trace={}, {:?})", rc_bgl.is_some(), r.screen_trace, r.config);
            r
        });
        let rt_reflect = rt_scene.as_ref().filter(|_| rt_refl_on).map(|s| {
            let r = rt_reflect::RtReflect::new_with_cache(d, &ctx.queue, s, radiance_cache.as_ref(), rt_gi.as_ref().and_then(|gi| gi.hit_cells()));
            if rt_features.glass_rt {
                r.set_glass_rt(true);
            }
            eprintln!("rt-reflect: on (glass_rt={}, {:?})", rt_features.glass_rt, r.config);
            r
        });
        let rt_shadow = rt_scene.as_ref().filter(|_| rt_shad_on).map(|s| {
            let r = rt_shadow::RtShadow::new(d, &ctx.queue, s);
            eprintln!("rt-shadow: on ({:?})", r.config);
            r
        });
        let rt_path_trace = rt_scene.as_ref().filter(|_| rt_features.path_trace).map(|s| {
            let r = rt_path_trace::RtPathTrace::new_with_sharc(d, &ctx.queue, s, sharc_bgl);
            eprintln!("path-trace: on ({:?})", r.config);
            r
        });
        // (`--contact-visibility`) the near-field pass is made with it too, as a visibility (rt_contact.rs)
        let rt_contact = rt_scene.as_ref().filter(|_| rt_features.rt_contact || rt_features.contact_visibility).map(|s| {
            let r = rt_contact::RtContact::new(d, &ctx.queue, s);
            eprintln!("rt-contact: on (contact_visibility={}, {:?})", rt_features.contact_visibility, r.config);
            r
        });
        // (`--light-field`) the forward passes' feed from the radiance cache (light_field.rs)
        let light_field = rt_scene.as_ref().filter(|_| rt_features.light_field).zip(rc_bgl).map(|(s, bgl)| {
            let r = light_field::LightField::new(d, &ctx.queue, s, bgl);
            eprintln!("light-field: on (forward feed from the radiance cache; ambient volume off unless --ambient-volume)");
            r
        });
        let groundcover = groundcover::GroundCover::default();
        groundcover.set_debug_ids(init.debug_ids);
        if n == 1 {
            groundcover.init_lawn(d, look_gpu.main_bind_group_layout(), init.sample_count, init.debug_ids, init.objects, init.vertices, init.indices, &aerial_gpu.view);
        }
        if devlog::channel_on(devlog::Channel::Gpu) {
            let vram_mb = (bytes.vertex + bytes.index + bytes.objects + bytes.draws + bytes.materials + bytes.groups + bytes.textures) as f64 / 1e6;
            devlog::info(
                devlog::Channel::Gpu,
                &format!(
                    "renderer ready objects={} groups={} compact={} city_classes={} rt_gi={} rt_reflect={} base_vram={vram_mb:.1}MB",
                    object_count,
                    init.groups.len(),
                    ctx.compaction(),
                    class_pipelines.is_some(),
                    rt_gi.is_some(),
                    rt_reflect.is_some(),
                ),
            );
        }
        let liquid_gpu = liquid::LiquidGpu::new(d);
        if look::shader_features().liquid_physics {
            look_gpu.set_liquid_textures(Some(&liquid_gpu.state_view), Some(&liquid_gpu.phase_view));
            if look::shader_features().liquid_micro {
                look_gpu.set_liquid_micro(Some(&liquid_gpu.micro_view));
            }
            bytes.textures += liquid_gpu.bytes;
        }
        let vt_class_path = classes && init.sample_count == 1 && !init.debug_ids
            && ctx.info.backend == wgpu::Backend::Metal;
        city_probe::validate_batch()?;
        city_probe::scalp::validate(vt_class_path)?;
        let vt_split = if vt_class_path && !vt_visible && pbr_pipeline::vt_split_feedback()
            && (!city_probe::enabled() || city_probe::writer_cost() || city_probe::coverage_enabled()) && virtual_texture::enabled()
            && city_recipe.volume_classes && city_recipe.special_active && city_recipe.glass_active
            && let Some(original) = class_rt_pipelines.as_ref()
        {
            city_recipe.active_vt(d, init.materials, original, shaded_builder.as_ref())
        } else { None };
        if city_probe::batch_study() {
            anyhow::ensure!(
                vt_split.as_ref().is_some_and(|s| s.batch.is_some())
                    && ctx.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES),
                "EO_LAB_VT_BATCH requires the full Metal split feedback and depth-copy path"
            );
        }
        let vt_control = if vt_class_path && city_probe::vt_control() {
            city_recipe.vt_pipelines(d, init.materials, city_probe::vt_split(), shaded_builder.as_ref())
        } else { None };
        // (the lab's `vt_visible` 0) the classes as they are without the option, on the same
        // attachments, so one running game can compare the two
        let vt_counting = (vt_visible && classes && lab::enabled())
            .then(|| city_recipe.counting().classes(d, init.materials, None).1).flatten();
        let vt_visible = vt_visible.then(|| virtual_texture::visible::Requests::new(d));
        let city_shaded = shaded_builder.and_then(|builder| builder.finish(d, None));
        if city_shaded.is_some() { bytes.textures += city_probe::shaded::BYTES; }
        // Lab rebuilds use the same capabilities as the launch set. The
        // ordinary hot-edit path still has no claim on the launch handles.
        let lab_city: Option<lab::CityBuild> = (classes && lab::enabled()).then(|| {
            let (recipe, d, materials, blend_rt) =
                (city_recipe.clone(), d.clone(), init.materials.to_vec(), blend_rt.clone());
            let target = city_shaded.as_ref().map(|set| set.target());
            let split_active = vt_split.is_some();
            let control_writer = vt_control.as_ref().map(|c| c.feedback.is_some());
            let keep_counting = vt_counting.is_some();
            Box::new(move || {
                let builder = target.as_ref().map(|_| city_probe::shaded::Builder::empty());
                let (p, rt) = recipe.classes(&d, &materials, builder.as_ref());
                let build_vt = |writer| recipe.vt_pipelines(&d, &materials, writer, builder.as_ref())
                    .expect("lab side lost the launch VT class layout");
                let split = split_active.then(|| {
                    let rt = rt.as_ref().expect("lab side lost the traced city classes");
                    recipe.active_vt(&d, &materials, rt, builder.as_ref())
                        .expect("lab VT classes do not cover this side's city")
                });
                let control = control_writer.map(build_vt);
                let counting = keep_counting.then(|| recipe.counting().classes(&d, &materials, None).1).flatten();
                let shaded = builder.map(|b| b.finish(&d, target.clone())
                    .expect("lab side lost its face-key pipelines"));
                if let Some(keys) = &shaded {
                    let rt = rt.as_ref().expect("face keys require traced city classes");
                    assert!(keys.covers(rt, split.as_ref()), "incomplete lab face-key pipeline set");
                }
                let glass = recipe.blend(&d, blend_features, blend_rt.as_ref().map(|(l, strip)| (l, *strip)));
                (p, rt, glass, lab::CityVariants { split, control, shaded, counting })
            }) as lab::CityBuild
        });
        let city_bins = class_rt_pipelines.as_ref().filter(|_| city_bins::on()).and_then(|classes| {
            city_bins::CityBins::new(d, &ctx.queue, &city_bins::Init {
                recipe: city_recipe.clone(),
                draw_layout: &draw_bgl,
                look_layout: look_gpu.main_bind_group_layout(),
                ownership_layout: cluster_draw.as_ref().and_then(|c| c.material_layout()),
                classes,
                materials: init.materials,
                objects: &objects,
                object_buf: &object_buf,
                draw_buf: &draw_buf,
                counter_buf: &counter_buf,
                index_buf: &index_buf,
                vertex_buf: &vertex_buf,
                cull_params: &cull_params_buf,
                hzb_layout: &occlusion_gpu.late_bgl,
            })
        });
        // (`--city-clusters`) the static draws' records (the scene's own, not the stress copies')
        if let Some(c) = city_bins.as_ref().and_then(|b| b.clusters.as_ref()).filter(|_| n == 1) {
            c.load(&ctx.queue, &objects, init.vertices, init.indices);
        }
        let glass_runs = blend_rt.as_ref().zip(blend_rt_pipeline.as_ref()).filter(|_| glass_runs::on() && n == 1 && ctx.compaction()).and_then(|((layout, strip), general)| {
            glass_runs::GlassRuns::new(d, &glass_runs::Init {
                recipe: city_recipe.clone(),
                features: blend_features,
                layout,
                strip: *strip,
                general,
                materials: init.materials,
                objects: &objects,
                blend_first: init.blend_first_object,
                draw_buf: &draw_buf,
                counter_buf: &counter_buf,
                vertices: init.vertices,
                indices: init.indices,
            })
        });
        let live_game = live_game::enabled().then(|| live_game::LiveGame::new(city_recipe, init.materials));
        let mut renderer = Self {
            object_count,
            base_object_count: init.objects.len() as u32,
            group_count: init.groups.len() as u32,
            compact: ctx.compaction(),
            counts,
            street_limits: (volume_classes && main_lists.is_some())
                .then(|| std::sync::Mutex::new(city_draws::StreetLimits::new(&objects, init.materials))),
            main_lists,
            last_view: std::sync::Mutex::new(None),
            vis_writes: std::sync::atomic::AtomicU64::new(0),
            vis_added: std::sync::atomic::AtomicU64::new(0),
            placed: Default::default(),
            far_fallback: !ctx.compaction() && far_city::FarCity::from_env().fallback,
            color_format: init.color_format,
            sample_count: init.sample_count,
            debug_ids: init.debug_ids,
            blend_first: if n > 1 { 0 } else { init.blend_first_object.min(object_count) },
            bounded: ctx.bounded_draws,
            draw_bounds: std::sync::Mutex::new(DrawBounds::new(d, object_count, capture)),
            vertex_buf,
            index_buf,
            object_buf,
            group_buf,
            _material_buf: material_buf,
            kit_textures: [albedo_tex, normal_tex, orm_tex],
            draw_buf,
            counter_buf,
            city_counts: city_counts::on().then(|| city_counts::Counts::new(d)),
            model_lods,
            cluster_draw,
            light_samples: Default::default(),
            cull_params_buf,
            frame_buf,
            lod_pipeline,
            cull_pipeline,
            cull_bg,
            late_pipeline,
            occlusion: occlusion_gpu,
            occlusion_enabled: std::sync::atomic::AtomicBool::new(ctx.compaction()),
            occlusion_frame: std::sync::atomic::AtomicBool::new(false),
            opaque_pipeline,
            opaque_rt_pipeline,
            blend_pipeline,
            blend_rt_pipeline,
            glass_pairs,
            class_pipelines,
            volume_classes,
            class_rt_pipelines,
            vt_control,
            vt_split,
            vt_visible,
            vt_counting,
            city_solid,
            city_bins,
            glass_runs,
            live_game,
            lab_city,
            lab_traced: None,
            lab_cull,
            draw_bg: std::sync::Mutex::new(draw_bg),
            blend_rt_draw_bg,
            blend_rt_draw_bgl,
            glass_hit_bgl,
            glass_hit: std::sync::Mutex::new(None),
            probe_draw_bg: std::sync::Mutex::new(probe_bg),
            probe: probe_gpu,
            hero_probe,
            hero_probe_draw_bgs,
            draw_bgl,
            kit_sampler: sampler,
            street_sampler,
            street_textures: std::sync::Mutex::new([street_albedo, street_nra]),
            look: look_gpu,
            facade: facade_gpu,
            signs: sign_gpu,
            aerial: aerial_gpu,
            rooms: rooms_gpu,
            hybrid_rooms,
            yards: yard_gpu,
            street_sem: street_sem_gpu,
            park_margins,
            park_aerial,
            park_pbr4k,
            station_signs,
            gltf_maps,
            facade_flags: std::sync::atomic::AtomicU32::new(facade::RUN_AGE | facade::RUN_DETAIL | facade::RUN_ATLAS2 | facade::RUN_PROBE | facade::RUN_ROOMS | facade::RUN_AGENT_HZB | facade::RUN_PROBE_DEFER), // + rooms, agent pyramid test, probe deferral
            bytes,
            multiplier: n,
            hlod_enter_m: init.hlod_enter_m,
            hlod_exit_m: init.hlod_exit_m,
            texture_layers: init.kit_layers,
            texture_res: res,
            material_count: init.materials.len() as u32,
            vertex_capacity,
            index_capacity,
            kit_radii: kit::DEFAULT_KIT_RADII,
            reach: Default::default(),
            street_radii: street::DEFAULT_STREET_RADII,
            agents: std::sync::OnceLock::new(), // agents
            props: std::sync::OnceLock::new(),  // props
            grove_sources: None,
            groundcover,
            frame_upload_bytes: std::sync::atomic::AtomicU64::new(0),
            ocean_life: std::sync::OnceLock::new(),
            water: std::sync::OnceLock::new(),  // water
            surf: std::sync::OnceLock::new(), // surf
            farshore: std::sync::OnceLock::new(), // farshore
            planet: None,
            planet_plants: std::sync::OnceLock::new(),
            mesh_decals: std::sync::OnceLock::new(), // (`--decals-by-cause`) reversed-Z mesh decal pass
            tyre_fx: std::sync::OnceLock::new(),
            landmarks: std::sync::OnceLock::new(), // landmarks
            cc0: cc0_gpu, // cc0
            view: std::sync::Mutex::new(view_detail::ViewTracker::new(Default::default())),
            hlod_map_buf,                           // hlod
            hlod_state_buf,                         // hlod
            hlod_flags_buf,                         // hlod
            hlod: std::sync::OnceLock::new(),       // hlod
            hlod_lights: std::sync::OnceLock::new(), // hlod
            far_cars: std::sync::OnceLock::new(),
            hlod_trees: std::sync::OnceLock::new(),  // hlod
            far_shadow: far_shadow::FarShadowGpu::new(d, far_shadow::scene_heights(&objects)), // lighting
            ambient: ambient::AmbientGpu::new(d),
            skyline_field: std::sync::OnceLock::new(),
            liquid: liquid_gpu,
            probe_grid: probe_grid::ProbeGridGpu::new(d), // lighting
            lab_probe_face,
            light_shadow: light_shadow::LightShadowGpu::new(d),
            lit_fog: lit_fog::LitFogGpu::new(d),
            lighting_ts: Default::default(),
            city_shaded,
            city_probe: (city_probe::enabled() && ctx.info.backend == wgpu::Backend::Metal
                && ctx.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES))
                .then(Default::default),
            split_finish: std::sync::OnceLock::new(),
            structures: std::sync::OnceLock::new(),
            queue: ctx.queue.clone(),
            rt_scene,
            radiance_cache,
            rc_frame: std::sync::atomic::AtomicU32::new(0),
            restir_di,
            rt_receivers: rt_live && rt_composite::receivers_enabled(),
            rt_composite,
            lumen_lamps: Default::default(),
            lumen_depths: (rt_gi.as_ref().is_some_and(|g| g.lumen_screen_trace_active())
                || rt_reflect.as_ref().is_some_and(|r| r.lumen_screen_trace_active()))
                .then(|| Box::new(rt_gi::lumen::screen::Depths::new(d))),
            rt_gi,
            rt_reflect,
            rt_shadow,
            rt_contact,
            light_field,
            rt_path_trace,
            rt_sharc,
            rt_restir_di,
            ranges: (!ctx.compaction() && n == 1 && pace::draw_ranges_on()).then(|| std::sync::Mutex::new(draw_ranges::DrawRanges::new(&objects, hlod::HlodOptions::from_env().on))),
            frame_ranges: std::sync::Mutex::new(None),
            shadow_casters: (n == 1 && shadow_bounds::copies()).then(|| {
                let mut b = shadow_bounds::ShadowBounds::new(&objects);
                b.set_groups(&groups);
                std::sync::Mutex::new(b)
            }),
            last_frustum: std::sync::Mutex::new(None),
            last_eye: std::sync::Mutex::new([0.0; 3]),
            photo_mode: photo_mode::PhotoModeGpu::new(&ctx.device, &ctx.queue), // photo mode
            keep_depth_readback: std::sync::atomic::AtomicBool::new(false),
            dof: look::shader_features().dof.then(|| dof::DofPass::new(&ctx.device)),
            motion_blur: look::shader_features().motion_blur.then(|| motion_blur::MotionBlurPass::new(&ctx.device)),
            cmaa2: std::sync::OnceLock::new(),
            metalfx: std::sync::OnceLock::new(),
            drs: std::sync::Mutex::new(drs::DrsController::new(drs::DrsConfig::default())),
        };
        if renderer.lumen_history_active() && let Some(scene) = &mut renderer.rt_scene {
            scene.lumen_attached = true;
        }
        Ok(renderer)
    }

    /// (`--scale-card`) Keep the scene depth stored after each frame (a bench reads it
    /// back with `scene_depth`); off by default, when the frame keeps or discards it as before.
    pub fn set_keep_depth(&self, on: bool) {
        self.keep_depth_readback.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// (`--scale-card`) The depth the scene was drawn into last frame: the TAAU target's
    /// own depth when the scene renders at a scaled size, else `depth` (the caller's).
    pub fn scene_depth(&self, depth: &wgpu::TextureView) -> wgpu::TextureView {
        self.look.scaled_depth_view().unwrap_or_else(|| depth.clone())
    }

    /// Bytes allocated by Pillar 5 gameplay DoF (`0` when compiled out / off).
    pub fn dof_bytes(&self) -> u64 {
        self.dof.as_ref().map_or(0, |d| d.bytes())
    }

    /// Bytes allocated by Pillar 5 per-pixel Motion Blur (`0` when compiled out / off).
    pub fn motion_blur_bytes(&self) -> u64 {
        self.motion_blur.as_ref().map_or(0, |m| m.bytes())
    }

    /// Bytes allocated by CMAA2 spatial anti-aliasing (`0` until enabled).
    pub fn cmaa2_bytes(&self) -> u64 {
        self.cmaa2.get().map_or(0, |c| c.bytes())
    }

    /// Bytes allocated by MetalFX temporal scaling prep targets (`0` until enabled).
    pub fn metalfx_bytes(&self) -> u64 {
        self.metalfx.get().map_or(0, |m| m.bytes())
    }

    /// Configure the closed-loop Dynamic Resolution Scaling (`--dynamic-res`) controller.
    /// Zero GPU allocations or bind-group rebuilds; changes take effect on the next frame.
    pub fn set_drs_config(&self, cfg: drs::DrsConfig) {
        self.drs.lock().unwrap().set_config(cfg);
    }

    /// Submit CPU work measured without the display wait when dynamic resolution is active.
    pub fn observe_drs_cpu_ms(&self, cpu_ms: f64) {
        self.drs.lock().unwrap().observe_cpu_ms(cpu_ms);
    }

    /// Feed the latest measured GPU frame time (ms) into the Dynamic Resolution controller.
    /// Returns `Some(new_scale)` when the active linear render scale stepped.
    pub fn observe_drs_gpu_ms(&self, gpu_ms: f64) -> Option<f32> {
        if !self.look.drs_active() {
            return None;
        }
        self.drs.lock().unwrap().observe_gpu_ms(gpu_ms)
    }

    /// Current linear DRS render scale (`1.0` when DRS is disabled).
    pub fn drs_scale(&self) -> f32 {
        self.drs.lock().unwrap().current_scale()
    }

    /// Snapshot of Dynamic Resolution statistics (scale, EMA GPU ms, budget, transitions).
    pub fn drs_stats(&self) -> drs::DrsStats {
        self.drs.lock().unwrap().stats()
    }

    /// Current quantized active render size `(rw, rh)` for the active output dimensions.
    pub fn drs_active_size(&self) -> (u32, u32) {
        let out = self.look.out_size();
        if self.look.drs_active() {
            self.drs.lock().unwrap().active_dims(out)
        } else {
            self.look.render_size()
        }
    }

    /// (`--rt-gi`) Whether a traced scene exists (a ray-traced pass runs: the
    /// option compiled in and a device with ray queries).
    pub fn rt_scene_live(&self) -> bool {
        self.view_rt_scene().is_some()
    }

    /// (`--hybrid-rooms`) Whether the Tier A instanced 3D interior rooms runtime is active.
    pub fn hybrid_rooms_live(&self) -> bool {
        self.hybrid_rooms.is_some()
    }

    /// (`--hybrid-rooms`) Register one resident 128 m `RUNG_NEAR` tile's Tier A rooms, and the windows of each (window_identity.rs).
    pub fn register_hybrid_rooms(&self, queue: &wgpu::Queue, tile_id: u32, rooms: &[eo_kit::interiors::PlannedRoom], glass: &[Vec<hybrid_rooms::HrInstance>]) {
        if let Some(hr) = &self.hybrid_rooms {
            hr.register_tile(queue, tile_id, rooms, glass);
        }
    }

    /// (`--hybrid-rooms`) Evict a 128 m `RUNG_NEAR` tile's Tier A rooms.
    pub fn evict_hybrid_rooms(&self, queue: &wgpu::Queue, tile_id: u32) {
        if let Some(hr) = &self.hybrid_rooms {
            hr.evict_tile(queue, tile_id);
        }
    }

    /// (`--hybrid-rooms`) Snapshot of resident Tier A rooms, tiles, furniture kits, and GPU bytes.
    pub fn hybrid_rooms_stats(&self) -> Option<hybrid_rooms::HybridRoomsStats> {
        self.hybrid_rooms.as_ref().map(|hr| hr.stats())
    }

    /// (`--rt-gi`, bench settling) Build the traced scene round the camera of
    /// the last `update` without drawing; true when it is whole (always true
    /// without one).
    pub fn rt_prepare(&self) -> bool {
        self.view_rt_scene().is_none_or(|s| s.prepare_with_props(&self.look, self.props.get().filter(|_| self.planet.is_none())))
    }

    /// (`--interior-pbr` with `--rt-gi` or `--rt-reflect`) Set (or clear) the market's enclosure and
    /// its practicals in the traced scene (nothing without one).
    pub fn set_rt_interior(&self, enclosure: Option<rt_scene::RtInteriorBox>, lights: &[rt_scene::RtInteriorLight]) {
        if let Some(s) = &self.rt_scene {
            s.set_interior(enclosure, lights);
        }
    }

    /// (`--rt-gi`) The traced scene, when there is one.
    pub fn rt_scene(&self) -> Option<&rt_scene::RtScene> {
        self.rt_scene.as_ref()
    }

    /// (`--radiance-cache`) The 3-cascade toroidal world-space DDGI radiance cache, when active.
    pub fn radiance_cache(&self) -> Option<&radiance_cache::RadianceCache> {
        self.radiance_cache.as_ref()
    }

    /// (`--restir-di`) Whether the half-resolution ReSTIR DI stochastic many-light shadowing pass is active.
    pub fn restir_di_active(&self) -> bool {
        self.restir_di.is_some()
    }

    /// (`--rt-gi`) The diffuse light's pass, when it runs.
    pub fn rt_gi(&self) -> Option<&rt_gi::RtGi> {
        self.rt_gi.as_ref()
    }

    fn lumen_history_active(&self) -> bool {
        self.lumen_depths.is_some()
            || self.rt_gi.as_ref().is_some_and(|g| g.lumen_screen_probes_active())
            || self.rt_reflect.as_ref().is_some_and(|r| r.lumen_reflections_active())
            || self.rt_scene.as_ref().is_some_and(|s| s.lumen_surface_cache_active())
            || self.radiance_cache.as_ref().is_some_and(|c| c.lumen_radiance_cache_active())
    }

    /// Explicit loss of the current view's coordinate frame. Region owners
    /// can notify the renderer even if no draw occurs between replacements.
    pub(crate) fn invalidate_lumen_region(&self) {
        if let Some(w) = self.water.get() { w.invalidate_water_gi(); }
        self.invalidate_lumen_on_cut(false);
    }

    fn invalidate_lumen_on_cut(&self, rt_eligible: bool) {
        // Includes explicit region loss and eligible scenes that went
        // empty during update. Standalone DI is independent of Lumen.
        if !rt_eligible {
            self.invalidate_ordered_di();
            // Plain RT mirrors also own camera history and a per-view glass target.
            if let Some(r) = &self.rt_reflect { r.invalidate_lumen_history(); }
        }
        if !self.lumen_history_active() { return; }
        let lamps_changed = rt_eligible && self.lumen_lamps.changed(self.look.sky.options().lights);
        if rt_eligible && !lamps_changed && !self.look.sky.is_reset_frame() { return; }
        // (`--hit-cache-regions`) the hit cells' light may be out of date
        if let Some(cells) = self.rt_gi.as_ref().and_then(|g| g.hit_cells()) { cells.wake(); }
        if let Some(depths) = &self.lumen_depths { depths.invalidate(); }
        // Sky history is permanently unavailable when post processing
        // is off. Never lend that screen image, but retain GI between
        // valid draws. Region loss also takes the explicit path above.
        if rt_eligible && !lamps_changed && !self.look.sky.options().any_post() { return; }
        let cause = if !rt_eligible { "region lost" } else if lamps_changed { "lamp switch" } else { "camera cut" };
        cache_log::note("lumen_cut", cause, 1);
        if let Some(gi) = &self.rt_gi { gi.invalidate_lumen_history(); }
        if rt_eligible && let Some(r) = &self.rt_reflect { r.invalidate_lumen_history(); }
        // A camera-only shot boundary retains world-space cards.
        let region_lost = !rt_eligible || !self.look.sky.history_available();
        if lamps_changed || region_lost {
            if let Some(s) = self.view_rt_scene() { s.invalidate_lumen_surface_cache(); }
            // Only the native cache has its own lamp key. A legacy cache
            // can also feed a Lumen view and needs an explicit reset.
            if let Some(c) = &self.radiance_cache && (region_lost || !c.lumen_radiance_cache_active()) {
                c.reset();
            }
        }
    }

    /// Reports memory, ownership and previous-frame validity without reading GPU buffers.
    pub fn lumen_history_report(&self) -> Option<serde_json::Value> {
        let gi = self.rt_gi.as_ref()?;
        let capture = self.lumen_depths.as_ref().map_or((0, false), |d| d.opaque_state());
        Some(gi.history_report(capture, self.object_buf.size()))
    }

    /// Number of frames that actually built the shared closest-depth chain.
    pub fn lumen_hzb_frames(&self) -> u64 {
        self.lumen_depths.as_ref().map_or(0, |d| d.frames.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub fn lumen_hzb_bytes(&self) -> u64 {
        self.lumen_depths.as_ref().map_or(0, |d| d.bytes())
    }

    /// (`--rt-reflect`) The reflections' pass, when it runs.
    pub fn rt_reflect(&self) -> Option<&rt_reflect::RtReflect> {
        self.rt_reflect.as_ref()
    }

    /// (`--rt-shadows`) The primary hardware RT sun shadows pass, when it runs.
    pub fn rt_shadow(&self) -> Option<&rt_shadow::RtShadow> {
        self.rt_shadow.as_ref()
    }

    /// (`--path-trace`) The opt-in multi-bounce path tracer, if active.
    pub fn rt_path_trace(&self) -> Option<&rt_path_trace::RtPathTrace> {
        self.rt_path_trace.as_ref()
    }

    /// (`--sharc` / `--realtime-pt`) The NVIDIA-style Spatial Hash Radiance Cache, if active.
    pub fn rt_sharc(&self) -> Option<&rt_sharc::RtSharc> {
        self.rt_sharc.as_ref()
    }

    /// (`--restir-di` / `--realtime-pt`) The NVIDIA ReSTIR DI direct local-light pass, if active.
    pub fn rt_restir_di(&self) -> Option<&rt_restir_di::RtRestirDi> {
        self.rt_restir_di.as_ref()
    }

    /// (`--rt-contact`) The traced near-field occlusion pass, when it runs.
    pub fn rt_contact(&self) -> Option<&rt_contact::RtContact> {
        self.rt_contact.as_ref()
    }

    /// (`--rt-gi`, `--rt-reflect`) The G-buffer and composite, when a traced pass runs.
    pub fn rt_composite(&self) -> Option<&rt_composite::RtComposite> {
        self.rt_composite.as_ref()
    }

    /// (`--rt-gi`) A BLAS source became resident (kit packs): traced from the next frame.
    pub fn rt_add(&self, key: rt_scene::RtKey, geoms: Vec<rt_scene::RtGeom>, min: glam::Vec3, max: glam::Vec3) {
        if let Some(s) = &self.rt_scene {
            s.add(key, geoms, min, max);
        }
    }

    /// (`--rt-gi`) A BLAS source left (an evicted kit pack): out of the TLAS at the next encode.
    pub fn rt_remove(&self, key: rt_scene::RtKey) {
        if let Some(s) = &self.rt_scene {
            s.remove(key);
        }
    }

    /// The lighting additions' timestamps for the coming encodes (bench): a
    /// set and the first of this frame's `lighting::QUERIES_PER_FRAME` slots;
    /// None to stop. With a set, every lighting hook writes its slots each frame.
    pub fn set_lighting_timestamps(&self, ts: Option<(wgpu::QuerySet, u32)>) {
        self.lighting_ts.set(ts);
    }

    /// Compact summary of indirect draw-call bounds for `[PERF:DRAWS]`.
    pub fn perf_draw_bounds_summary(&self) -> String {
        let routed = self.props.get().map_or(0, |p| p.leaf_pbr_routed_draws());
        let classes = self.class_pipelines.is_some();
        if let Some(c) = &self.counts {
            let stats = c.stats();
            let mut total_bounds: u64 = routed as u64;
            let mut total_ovf: u64 = 0;
            let mut parts = Vec::with_capacity(stats.len());
            for s in &stats {
                total_ovf += s.overflows;
                if !s.active {
                    parts.push(format!("{}=idle", s.label));
                    continue;
                }
                let sum: u64 = s.bounds.iter().map(|&b| b as u64).sum();
                total_bounds += sum;
                parts.push(format!("{}={sum}({:?})", s.label, s.bounds));
            }
            // the newest list found cut short (counted.rs `Overflow`).
            let last = c.overflows_since(c.overflow_serial().saturating_sub(1)).last().map_or_else(String::new, |o| format!(" last_overflow=\"{o}\""));
            format!(
                "mode=count_emulation city_classes={classes} total_cpu_draws={total_bounds} leaf_pbr_routed={routed} overflows={total_ovf} {}{last}",
                parts.join(" ")
            )
        } else {
            format!("mode={} city_classes={classes} leaf_pbr_routed={routed}", if self.compact { "indirect_count" } else { "fixed_slots" })
        }
    }

    /// The far sun shadow maps (`--far-shadows`; far_shadow.rs): `rings`
    /// (1 or 2) maps of `eo_look::shadow::FAR_MAP_SIZE`, two layers each, bound
    /// at group 1 binding 12. Drawn and sampled while
    /// `look.options.lighting.far_shadows` is on (at most the rings attached).
    /// Once; returns the bytes allocated.
    pub fn attach_far_shadows(&self, ctx: &GpuContext, rings: u8) -> u64 {
        let _ = ctx;
        self.far_shadow.attach(self, rings)
    }

    /// The probe grid (`--probe-grid`; probe_grid.rs): `level` (1: 4 probes
    /// of 128 px, 2: 9 of 256 px) cubes at the street `anchors`, bound at
    /// group 1 bindings 15 and 16. While `look.options.lighting.probe_grid`
    /// is on it captures (one face a frame, in place of the single probe,
    /// which stands down) and every lit pass reads it. Once; returns the
    /// bytes allocated (0 with no anchor: the single probe stays).
    pub fn attach_probe_grid(&self, ctx: &GpuContext, level: u8, anchors: probe_grid::Anchors) -> u64 {
        let _ = ctx;
        if anchors.is_empty() {
            return 0;
        }
        if let Some(c) = self.counts.as_ref().filter(|_| self.bounded && !self.probe.in_count_emulation()) {
            // (the bounded draws) the grid draws its faces through the probe's
            // list and has no count pass: the list goes to the count emulation,
            // and the single probe's faces with it (`plan_bounds` stands down).
            self.probe.register_counts(c);
        }
        self.probe_grid.attach(self, level, anchors)
    }

    /// Upload up to `interior_volumes::MAX_INTERIOR_VOLUMES` (32) active multi-volume interior
    /// descriptors (`LookGpu::set_interior_volumes`, group 1 binding 25 `lx_interiors`).
    pub fn set_interior_volumes(&self, queue: &wgpu::Queue, volumes: &[interior_volumes::InteriorVolume]) {
        self.look.set_interior_volumes(queue, volumes);
    }

    /// Register static box-bounded interior/landmark reflection probes into `probe_grid`.
    /// When `probe_grid` is not yet attached and outdoor `--probe-grid` is off (`medium` tier),
    /// lazily attaches a compact 128 px interior grid (`interior_level`, 6 active probes / 8 slots)
    /// that stays 100% idle outdoors and captures only when the camera enters a registered interior
    /// probe box without evicting multi-level station probes.
    pub fn add_interior_probes(&self, probes: &[probe_grid::InteriorProbe]) {
        if probes.is_empty() {
            return;
        }
        if !self.probe_grid.attached()
            && self.look.options.lighting.probe_grid == 0
            && look::shader_features().interior_volumes_active()
        {
            if let Some(c) = self.counts.as_ref().filter(|_| self.bounded && !self.probe.in_count_emulation()) {
                self.probe.register_counts(c);
            }
            let anchors = probe_grid::Anchors::default().with_interior_probes(probes);
            self.probe_grid.attach_level(self, probe_grid::interior_level(), anchors);
        } else {
            self.probe_grid.add_interior_probes(probes);
        }
    }

    /// Attach the grade-separated roads once built: their far and coarse
    /// levels are written into the start of the arena reserved for them (their
    /// objects, groups and materials are in the tables the renderer was made
    /// with, `structures::StructurePrepared`); the near level streams through
    /// the app's upload queue (`structures::StructuresRuntime`). Returns the
    /// GPU bytes it allocated beyond the arenas (none). eo-app calls it only
    /// with `--structures` and a non-empty world.
    pub fn attach_structures(&self, ctx: &GpuContext, prepared: &structures::StructurePrepared, placement: structures::Placement, arena: structures::StructuresArena) -> u64 {
        let s = self.structures.get_or_init(|| structures::StructuresGpu::attach(ctx, self, prepared, placement, arena));
        s.bytes()
    }

    /// slots the fixed-slot lists issued last frame and slots they hold (None: whole lists).
    pub fn draw_range_stats(&self) -> Option<(u64, u64)> {
        self.ranges.as_ref().map(|r| {
            let r = r.lock().unwrap();
            (r.issued, r.slots)
        })
    }

    /// The upload ring has staged object bytes, but their submission can still be delayed.
    pub fn note_object_write(&self, offset: u64, data: &[u8]) {
        if let Some(limits) = &self.street_limits {
            limits.lock().unwrap().stage(offset, data.len());
        }
        if let Some(g) = &self.glass_runs {
            g.stage(offset, data);
        }
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().staged(offset, data);
        }
        self.track_object_write(offset, data);
    }

    fn note_direct_object_write(&self, offset: u64, data: &[u8]) {
        if let Some(limits) = &self.street_limits {
            limits.lock().unwrap().write(offset, data);
        }
        if let Some(g) = &self.glass_runs {
            g.write(offset, data);
        }
        self.track_object_write(offset, data);
    }

    fn track_object_write(&self, offset: u64, data: &[u8]) {
        let objs = (data.len() / std::mem::size_of::<scene::GpuObject>()).max(1) as u64;
        self.note_vis_added(objs);
        if let Some(r) = &self.ranges {
            r.lock().unwrap().write(offset, data);
        }
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().write(offset, data);
        }
    }

    /// turn the view-gated best-quality layer on or off (and its numbers).
    pub fn set_view_detail(&self, config: view_detail::ViewDetailConfig) {
        if let Ok(mut v) = self.view.lock() {
            v.config = config;
        }
    }

    /// take this frame's camera at view-clock `t` seconds (None:
    /// the tracker's own clock: the last time given, else the wall clock).
    /// `update` calls it with None, so a caller that gives no time gets the
    /// view one frame late, which the hysteresis and the turn prediction cover.
    pub fn observe_view(&self, cam: &Camera, t: Option<f64>) {
        if let Ok(mut v) = self.view.lock() {
            match t {
                Some(t) => v.observe_at(cam, t),
                None => {
                    let t = v.clock();
                    v.observe(cam, t);
                }
            }
        }
    }

    /// the last observed widened view (None when off).
    pub fn view_cone(&self) -> Option<view_detail::ViewCone> {
        self.view.lock().ok().and_then(|v| v.cone())
    }

    /// stage 3, one point sprite per street lamp past the near lights (once). Returns the bytes allocated.
    pub fn attach_far_lights(&self, ctx: &GpuContext, lamps: &[eo_sky::lights::LampLight]) -> u64 {
        if self.hlod_lights.get().is_some() || !hlod::HlodOptions::from_env().on || !hlod::HlodOptions::from_env().lamps {
            return 0;
        }
        let l = hlod_lights::FarLights::new(&hlod_lights::FarLightsInit {
            device: &ctx.device,
            sky: &self.look.sky,
            draw_bgl: &self.draw_bgl,
            main_bgl: self.look.main_bind_group_layout(),
            sample_count: self.sample_count,
            debug_ids: self.debug_ids,
            lamps,
        });
        let b = l.bytes;
        let _ = self.hlod_lights.set(l);
        b
    }

    /// (`--far-car-lights`) the far city's moving car lamps on `lanes` (once,
    /// after `attach_far_lights`, whose pass draws them). Returns the bytes allocated.
    pub fn attach_far_cars(&self, ctx: &GpuContext, lanes: &[far_cars::FarLane]) -> u64 {
        if !far_cars::on() || self.far_cars.get().is_some() || self.hlod_lights.get().is_none() {
            return 0;
        }
        let c = far_cars::FarCars::new(&ctx.device, &self.draw_bgl, self.look.main_bind_group_layout(), self.sample_count, self.debug_ids, lanes);
        let b = c.bytes;
        let _ = self.far_cars.set(c);
        b
    }

    /// stage 4, the distant trees' pipeline and buffer (once; the list
    /// comes later: `hlod_trees.get()?.supply`). Returns the bytes allocated.
    pub fn attach_far_trees(&self, ctx: &GpuContext) -> u64 {
        self.attach_far_trees_for_park(ctx, 0)
    }

    pub fn attach_far_trees_for_park(&self, ctx: &GpuContext, park_crowns: u32) -> u64 {
        if self.hlod_trees.get().is_some() || !(self.compact || self.far_fallback || self.look.options.cove_detail || park_crowns > 0) || !hlod::HlodOptions::from_env().on || !hlod::HlodOptions::from_env().trees {
            return 0;
        }
        let use_list = !ctx.indirect_count && !self.bounded && (self.compact || self.far_fallback);
        let t = hlod_trees::FarTrees::new(&hlod_trees::FarTreesInit {
            // without the compacted lists: every far tree from the fixed-size lists (`far_fallback`),
            // else the Black Point grove alone (`--cove-detail`)
            local_only: !self.compact && !self.far_fallback,
            cove_detail: self.look.options.cove_detail,
            park_crowns,
            canopy: self.look.options.cove_detail && self.look.options.cove_canopy,
            device: &ctx.device,
            draw_bgl: &self.draw_bgl,
            main_bgl: self.look.main_bind_group_layout(),
            late_bgl: &self.occlusion.late_bgl,
            sample_count: self.sample_count,
            debug_ids: self.debug_ids,
            fallback: use_list,
            late_discard: !self.compact,
            impostors: tree_impostors::enabled(),
        });
        if let Some(c) = self.counts.as_ref().filter(|_| !self.bounded && !t.uses_list()) {
            t.register_counts(c); // (the bounded draws: its guards instead)
        }
        let b = t.bytes;
        let _ = self.hlod_trees.set(t);
        b
    }

    /// the far layer's GPU side (once; later calls are ignored).
    /// Draws from the compacted lists (multi-draw-indirect-count, or its
    /// emulation), else from fixed-size lists (`far_fallback`); with neither the
    /// far layer stays off and the boxes draw as before. Returns the bytes allocated.
    pub fn attach_hlod(&self, ctx: &GpuContext, opts: &hlod::HlodOptions) -> u64 {
        if self.hlod.get().is_some() || !(self.compact || self.far_fallback) || !opts.on {
            return 0;
        }
        let h = hlod::HlodGpu::new(&hlod::HlodInit {
            device: &ctx.device,
            draw_bgl: &self.draw_bgl,
            main_bgl: self.look.main_bind_group_layout(),
            late_bgl: &self.occlusion.late_bgl,
            state_buf: &self.hlod_state_buf,
            flags_buf: &self.hlod_flags_buf,
            sample_count: self.sample_count,
            debug_ids: self.debug_ids,
            opts: *opts,
            fallback: !self.compact,
        });
        if let Some(c) = self.counts.as_ref().filter(|_| !self.bounded) {
            h.register_counts(c); // (the bounded draws: its guards instead)
        }
        let b = h.total_bytes();
        let _ = self.hlod.set(h);
        b
    }

    /// Upload and bind the citywide 2.5D skyline heightfield + horizon sky-visibility /
    /// bent-normal map (group 1 binding 24, `look.lx[15]`). Returns GPU bytes allocated.
    pub fn attach_skyline_field(&self, ctx: &GpuContext, baked: &skyline_field::BakedSkylineField) -> u64 {
        if self.skyline_field.get().is_some() {
            return 0;
        }
        let gpu = skyline_field::SkylineFieldGpu::upload(&ctx.device, &ctx.queue, baked);
        let bytes = gpu.bytes;
        let params = gpu.params;
        if self.skyline_field.set(gpu).is_ok() {
            if let Some(g) = self.skyline_field.get() {
                self.look.set_skyline_field(Some(&g.view), params);
            }
        }
        bytes
    }

    /// Install the terrain/bathymetry/shoreline provider for the unified camera-local
    /// 2D liquid shallow-water solver (`--liquid-physics` / `--no-liquid-physics`).
    pub fn attach_liquid_bed(&self, src: liquid::LiquidBedSource) {
        self.liquid.set_bed_source(src);
    }

    /// Provide per-frame dynamic fluid impulses (wading player feet/shoes, floating boat hulls,
    /// moving vehicle tires) to the unified liquid solver and near-field grass parting.
    pub fn set_liquid_impulses(&self, impulses: &[liquid::LiquidImpulse]) {
        self.liquid.set_impulses(impulses);
        self.groundcover.set_bend_impulses(impulses);
    }

    /// each LOD group's far cell (`hlod_bake::NO_CELL`: none), written once.
    pub fn write_hlod_map(&self, queue: &wgpu::Queue, group_cell: &[u32]) {
        self.note_vis_write();
        let n = (self.hlod_map_buf.size() / 4) as usize;
        let words: Vec<u32> = (0..n).map(|g| group_cell.get(g).copied().unwrap_or(u32::MAX)).collect();
        queue.write_buffer(&self.hlod_map_buf, 0, bytemuck::cast_slice(&words));
        if let Some(r) = &self.ranges {
            r.lock().unwrap().set_hlod_map(&words);
        }
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().set_hlod_map(&words);
        }
    }

    /// the wire members' pipeline over the city's own groups (once;
    /// nothing on a debug-ids renderer, whose ground truth leaves blended members out).
    pub fn attach_landmark_wires(&self, ctx: &GpuContext, vertices: &[landmarks::WireVertex], indices: &[u32]) -> u64 {
        if self.landmarks.get().is_some() || self.debug_ids {
            return 0;
        }
        let w = landmarks::LandmarksGpu::new(&landmarks::WireInit {
            device: &ctx.device,
            draw_bgl: &self.draw_bgl,
            main_bgl: self.look.main_bind_group_layout(),
            group_buf: &self.group_buf,
            sample_count: self.sample_count,
            vertices,
            indices,
            sky_view: self.look.sky.atmo_tables().0,
        });
        let bytes = w.as_ref().map(|w| w.bytes).unwrap_or(0);
        if let Some(w) = w {
            let _ = self.landmarks.set(w);
        }
        bytes
    }

    /// One budgeted write (see `upload::UploadQueue`). Object writes are
    /// repeated for every stress copy. Only object and LOD-group table writes
    /// can change what the city/shadow/probe culls select (`note_vis_added`).
    pub fn write(&self, queue: &wgpu::Queue, target: upload::Target, offset: u64, data: &[u8]) {
        match target {
            upload::Target::Object if self.multiplier > 1 => {
                let objs = (data.len() / std::mem::size_of::<scene::GpuObject>()).max(1) as u64;
                self.note_vis_added(objs.saturating_mul(self.multiplier as u64));
            }
            upload::Target::Group => {
                // Full GpuLodGroup slices (kit) or single 4-byte ready words (street/models):
                // conservative upper bound of 2 newly visible objects per flipped group.
                let groups = (data.len() / std::mem::size_of::<GpuLodGroup>()).max(1) as u64;
                self.note_vis_added(groups.saturating_mul(2));
            }
            upload::Target::PropInstances => {
                // Direct writes (tile eviction, tests) count as visibility writes; per-frame
                // boat pose updates use `write_prop_poses` (`write_quiet`) and staged tile
                // uploads go through `UploadQueue` (`note_streamed_bytes`).
                self.note_vis_write_of("prop records", false);
            }
            _ => {}
        }
        self.write_quiet(queue, target, offset, data);
    }

    /// Props moved within their own culling spheres (eo-app's moored boats, posed
    /// on the sea every frame): budgeted, counted and timed like `write`, but not a
    /// `note_vis_write`. No emulated list reads the props' instances (their cull and
    /// lists are the props' own), and an afloat boat's sphere already holds its roll
    /// and pitch (props_cull.wgsl `pr_sphere`), so a still view stays quiet
    /// (counted.rs `ViewStep::quiet`) and keeps its motion-aware bounds.
    pub fn write_prop_poses(&self, queue: &wgpu::Queue, offset: u64, data: &[u8]) {
        self.write_quiet(queue, upload::Target::PropInstances, offset, data);
    }

    fn write_quiet(&self, queue: &wgpu::Queue, target: upload::Target, offset: u64, data: &[u8]) {
        let t = std::time::Instant::now(); // hitch
        self.frame_upload_bytes.fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
        self.write_untimed(queue, target, offset, data);
        hitch::note_write_to(hitch_target(target), data.len() as u64, t.elapsed().as_secs_f64() * 1e3); // hitch // hitch2: per target
    }

    /// the buffer a streamed write lands in, for the upload stager's GPU
    /// copies (None: a texture, or the stress copies of the object table, which
    /// `write` repeats).
    pub fn upload_buffer(&self, target: upload::Target) -> Option<&wgpu::Buffer> {
        use upload::Target;
        match target {
            Target::Vertex => Some(&self.vertex_buf),
            Target::Index => Some(&self.index_buf),
            Target::Group => Some(&self.group_buf),
            Target::Age => Some(&self.facade.age_buf),
            Target::Object => (self.multiplier <= 1).then_some(&self.object_buf),
            Target::PropInstances => self.props.get().map(|p| p.instance_buffer()),
            Target::PropWires => self.props.get().map(|p| p.wire_buffer()),
            Target::PropLights => self.props.get().map(|p| p.lights_buffer()),
            Target::DistrictLights { .. } => None,
            Target::Texture { .. } | Target::Cc0Texture { .. } => None,
            // the street decal grid and records (once the CC0 buffers are attached).
            Target::Cc0Grid => self.cc0.grid_buffer(),
            Target::Cc0Decals => self.cc0.decals_buffer(),
            Target::StreetSemantics => self.street_sem.live_buffer(),
            Target::AmbientVolume { .. } | Target::AmbientPlane { .. } => None, // through the ambient's own staging (lighting)
        }
    }

    /// the texture subresource a streamed write lands in, for the
    /// upload stager's row-band GPU copies (None: not a texture). cc0: the
    /// CC0 arrays' BC mips too, banded in whole block rows.
    pub fn upload_texture(&self, target: upload::Target) -> Option<UploadTexture<'_>> {
        let (tex, layer, mip) = match target {
            upload::Target::Texture { map, layer, mip } => (self.kit_textures.get(map as usize)?, layer, mip),
            upload::Target::Cc0Texture { array, layer, mip } => (self.cc0.array(array)?, layer as u32, mip as u32),
            _ => return None,
        };
        UploadTexture::of(tex, mip, layer)
    }

    /// streamed bytes copied to the GPU this frame outside `write` (the
    /// upload stager's copies), counted like a write for the probe deferral.
    pub fn note_streamed(&self, bytes: u64) {
        self.note_streamed_bytes(bytes);
        if bytes > 0 {
            self.note_vis_write();
        }
    }

    /// Streamed bytes accounted for probe deferral without marking cull tables dirty
    /// (for bulk vertex, index, texture, or prop uploads that do not change cull selection).
    pub fn note_streamed_bytes(&self, bytes: u64) {
        // (`--local-shadow-updates`) the city's own buffers say so themselves
        // (`note_city_copy`, `write_hlod_flags_inner`)
        if bytes != 0 { self.shadow_write("streamed bytes", false); }
        self.frame_upload_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Non-kit textures (e.g. impostors) cannot change static sun depth.
    /// Masked kit layers use the targeted invalidation below.
    pub fn note_streamed_texture_bytes(&self, bytes: u64) {
        self.note_texture_batch(bytes, false);
    }

    fn note_texture_batch(&self, bytes: u64, touched_mask: bool) {
        if touched_mask {
            self.shadow_write("alpha mask", true);
        } else if bytes != 0 {
            self.invalidate_for_texture();
        }
        self.frame_upload_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    fn invalidate_for_texture(&self) {
        if !lab::toggle_bool("shadow_texture_keep", shadow_bounds::asked()) {
            self.shadow_write("texture", false);
        }
    }

    /// A write that would drop the virtual sun pages, by `cause`. With
    /// `--local-shadow-updates`, one that changes no page's `casters` keeps them.
    fn shadow_write(&self, cause: &'static str, casters: bool) {
        if !casters && shadow_local::on() {
            if let Some(maps) = &self.look.virtual_maps {
                maps.spare();
            }
            return;
        }
        if self.look.virtual_maps.is_some() {
            cache_log::note("sun_page_writes", cause, 1);
        }
        self.invalidate_shadow_sources();
    }

    /// Vertices rewritten in place: the pages under their old and new places are
    /// dropped (`--local-shadow-updates`, shadow_local.rs); else every page.
    fn vertices_placed(&self, vertex_at: u32, vertices: &[Vertex]) {
        // (`--city-clusters`) a box over a rewritten vertex may not hold
        if let Some(c) = self.city_clusters() {
            c.touched(vertex_at..vertex_at + vertices.len() as u32);
        }
        let change = if shadow_local::on() && self.multiplier <= 1 {
            self.placed.lock().unwrap().write(vertex_at, vertices)
        } else {
            self.placed.lock().unwrap().forget(vertex_at, vertices.len() as u32);
            shadow_local::Change::Unknown
        };
        let Some(maps) = &self.look.virtual_maps else { return };
        match change {
            shadow_local::Change::Same => maps.spare(),
            shadow_local::Change::Within(b) => {
                cache_log::note("sun_page_writes", "vertices moved", 1);
                maps.moved(b);
            }
            shadow_local::Change::Unknown => self.shadow_write("vertex rewrite", true),
        }
    }

    /// Bytes `offset .. offset + len` of the city's vertices changed by another writer.
    fn forget_placed(&self, offset: u64, len: u64) {
        let size = std::mem::size_of::<Vertex>() as u64;
        let first = offset / size;
        self.placed.lock().unwrap().forget(first as u32, ((offset + len).div_ceil(size) - first) as u32);
        if let Some(c) = self.city_clusters() {
            c.touched(first as u32..(offset + len).div_ceil(size) as u32);
        }
    }

    /// A staged copy landed in `buf` (the upload stager).
    pub(crate) fn note_city_copy(&self, buf: &wgpu::Buffer, offset: u64, len: u64) {
        if *buf == self.vertex_buf {
            self.forget_placed(offset, len);
        }
        if shadow_local::on() && (*buf == self.vertex_buf || *buf == self.index_buf || *buf == self.object_buf || *buf == self.group_buf) {
            self.shadow_write("streamed city copy", true);
        }
    }

    /// A structural write that can change what the cull selects (counted.rs `ViewStep::quiet`).
    pub fn note_vis_write(&self) {
        self.note_vis_write_of("structural write", true);
    }

    /// `casters`: the write can change what a static sun page draws.
    fn note_vis_write_of(&self, cause: &'static str, casters: bool) {
        self.shadow_write(cause, casters);
        self.vis_writes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// An incremental object/group streaming delta (upper bound on newly visible objects).
    pub fn note_vis_added(&self, objs: u64) {
        if objs > 0 {
            self.shadow_write("objects added", true);
            self.vis_added.fetch_add(objs, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Such structural writes so far.
    pub fn vis_writes(&self) -> u64 {
        self.vis_writes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Incremental streamed objects/group-equivalents written so far.
    pub fn vis_added(&self) -> u64 {
        self.vis_added.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// the device (the upload stager makes its chunks with it).
    pub fn gpu_device(&self) -> &wgpu::Device {
        &self.look.device
    }

    /// Rewrite static vertices in place from `vertex_at` (a lift's car and doors, moved on a ride: eo-app
    /// lifts.rs). Bounds stay as built. With `--trace-authored`, notify only the traced chunks that
    /// reference these vertices so their next traversal and hit shader see the same pose.
    pub fn write_vertices(&self, queue: &wgpu::Queue, vertex_at: u32, vertices: &[Vertex]) {
        self.vertices_placed(vertex_at, vertices);
        queue.write_buffer(&self.vertex_buf, vertex_at as u64 * std::mem::size_of::<Vertex>() as u64, bytemuck::cast_slice(vertices));
        if let Some(scene) = &self.rt_scene {
            scene.vertices_written(vertex_at, vertices);
        }
    }

    /// Rewrite vertices that moved, from `vertex_at`: `write`, and with
    /// `--refit-moved-ray-vertices` the ray structures that hold them are
    /// refitted (rt_scene/moved.rs). Off, it is `write` alone.
    pub fn write_moved(&self, queue: &wgpu::Queue, vertex_at: u32, vertices: &[Vertex]) {
        let offset = u64::from(vertex_at) * std::mem::size_of::<Vertex>() as u64;
        if shadow_local::on() {
            // as `write`, the pages told by the vertices' places
            let t = std::time::Instant::now(); // hitch
            let data: &[u8] = bytemuck::cast_slice(vertices);
            self.vertices_placed(vertex_at, vertices);
            self.frame_upload_bytes.fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
            queue.write_buffer(&self.vertex_buf, offset, data);
            hitch::note_write_to(hitch_target(upload::Target::Vertex), data.len() as u64, t.elapsed().as_secs_f64() * 1e3);
        } else {
            self.write(queue, upload::Target::Vertex, offset, bytemuck::cast_slice(vertices));
        }
        if rt_scene::moved::on() && let Some(scene) = &self.rt_scene {
            scene.vertices_written(vertex_at, vertices);
        }
    }

    fn write_untimed(&self, queue: &wgpu::Queue, target: upload::Target, offset: u64, data: &[u8]) {
        match target {
            upload::Target::Vertex => {
                self.forget_placed(offset, data.len() as u64);
                self.shadow_write("vertex write", true);
            }
            upload::Target::Index => self.shadow_write("index write", true),
            upload::Target::Texture { map: 0, layer, .. } if self.look.shadow_mask_write(layer) => self.shadow_write("alpha mask", true),
            upload::Target::Texture { .. } => self.invalidate_for_texture(),
            _ => {}
        }
        use upload::Target;
        match target {
            Target::Vertex => queue.write_buffer(&self.vertex_buf, offset, data),
            Target::Index => queue.write_buffer(&self.index_buf, offset, data),
            Target::Group => {
                queue.write_buffer(&self.group_buf, offset, data);
                self.note_group_write(offset, data);
            }
            Target::Age => queue.write_buffer(&self.facade.age_buf, offset, data), // facade
            Target::Object => {
                if self.multiplier <= 1 {
                    queue.write_buffer(&self.object_buf, offset, data);
                    self.note_direct_object_write(offset, data);
                } else {
                    let objs: Vec<GpuObject> = bytemuck::pod_collect_to_vec(data);
                    for k in 0..self.multiplier {
                        let d = scene::copy_offset(k);
                        let copies: Vec<GpuObject> = objs
                            .iter()
                            .map(|o| GpuObject {
                                min: [o.min[0] + d[0], o.min[1] + d[1], o.min[2] + d[2]],
                                max: [o.max[0] + d[0], o.max[1] + d[1], o.max[2] + d[2]],
                                copy: k,
                                ..*o
                            })
                            .collect();
                        let at = offset + (k * self.base_object_count) as u64 * std::mem::size_of::<GpuObject>() as u64;
                        queue.write_buffer(&self.object_buf, at, bytemuck::cast_slice(&copies));
                    }
                }
            }
            // the street prop instance arena.
            Target::PropInstances => {
                if let Some(p) = self.props.get() {
                    queue.write_buffer(p.instance_buffer(), offset, data);
                    p.note_instances(offset, data);
                }
            }
            // wire segments and lamp lights.
            Target::PropWires => {
                if let Some(p) = self.props.get() {
                    queue.write_buffer(p.wire_buffer(), offset, data);
                }
            }
            Target::DistrictLights { key } => {
                if let Some(p) = self.props.get() {
                    // An empty list still owns its tile. Finish writes are
                    // byte vectors and need not be aligned to GpuLampLight.
                    let owned;
                    let lamps = if data.is_empty() {
                        &[][..]
                    } else {
                        queue.write_buffer(p.lights_buffer(), offset, data);
                        if let Ok(lights) = bytemuck::try_cast_slice(data) {
                            lights
                        } else {
                            let size = std::mem::size_of::<props::GpuLampLight>();
                            assert_eq!(data.len() % size, 0);
                            owned = data.chunks_exact(size).map(bytemuck::pod_read_unaligned).collect::<Vec<_>>();
                            &owned
                        }
                    };
                    self.look.sky.set_district_lights(queue, key, Some(lamps));
                }
            }
            Target::PropLights => {
                if let Some(p) = self.props.get() {
                    queue.write_buffer(p.lights_buffer(), offset, data);
                }
            }
            // the CC0 arrays, the street decal grid and records.
            Target::Cc0Texture { .. } | Target::Cc0Grid | Target::Cc0Decals => self.cc0.write(queue, target, offset, data),
            Target::StreetSemantics => self.street_sem.write(queue, offset, data),
            // the ambient volume's tiles and its plane (lighting).
            Target::AmbientVolume { .. } | Target::AmbientPlane { .. } => self.ambient.write(queue, target, offset, data),
            Target::Texture { map, layer, mip } => {
                let tex = &self.kit_textures[map as usize];
                let r = (tex.width() >> mip).max(1);
                // `offset` is a byte offset into the mip and `data` whole
                // rows, so a mip can go in row bands (offset 0 and the whole mip: as before).
                let row = r as u64 * 4;
                let (y0, rows) = ((offset / row) as u32, (data.len() as u64 / row) as u32);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: tex, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: y0, z: layer }, aspect: wgpu::TextureAspect::All },
                    data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(rows) },
                    wgpu::Extent3d { width: r, height: rows, depth_or_array_layers: 1 },
                );
            }
        }
    }

    /// Write a streamed model into its reserved range (vertices at
    /// `vertex_at`, indices at `index_at`, objects at `object_at`, all
    /// absolute) and mark its LOD group resident. Supply the complete cooked
    /// part list and the same material table used to initialize this renderer.
    /// Runs once per model arrival, never per frame.
    pub fn upload_model(
        &self,
        queue: &wgpu::Queue,
        vertex_at: u32,
        vertices: &[Vertex],
        index_at: u32,
        indices: &[u32],
        object_at: u32,
        objects: &[GpuObject],
        group: u32,
        materials: &[GpuMaterial],
    ) {
        if self.look.options.pbr.has(brdf::PbrFeatures::LIGHTING) {
            self.look.pbr_sources.lock().unwrap().ingest(objects, vertices, indices, vertex_at, index_at);
        }
        self.forget_placed(vertex_at as u64 * std::mem::size_of::<Vertex>() as u64, std::mem::size_of_val(vertices) as u64);
        self.shadow_write("model upload", true);
        self.queue_model_panes(
            authored::ArenaBase { vertex: vertex_at, index: index_at, object: object_at },
            objects, vertices, indices,
        );
        queue.write_buffer(&self.vertex_buf, vertex_at as u64 * std::mem::size_of::<Vertex>() as u64, bytemuck::cast_slice(vertices));
        queue.write_buffer(&self.index_buf, index_at as u64 * 4, bytemuck::cast_slice(indices));
        for k in 0..self.multiplier {
            let copies: Vec<GpuObject>;
            let data: &[GpuObject] = if k == 0 {
                objects
            } else {
                let d = scene::copy_offset(k);
                copies = objects
                    .iter()
                    .map(|o| GpuObject {
                        min: [o.min[0] + d[0], o.min[1] + d[1], o.min[2] + d[2]],
                        max: [o.max[0] + d[0], o.max[1] + d[1], o.max[2] + d[2]],
                        copy: k,
                        ..*o
                    })
                    .collect();
                &copies
            };
            let at = (k * self.base_object_count + object_at) as u64 * std::mem::size_of::<GpuObject>() as u64;
            queue.write_buffer(&self.object_buf, at, bytemuck::cast_slice(data));
            if k == 0 {
                self.note_direct_object_write(at, bytemuck::cast_slice(data));
            }
        }
        if let Some(s) = &self.rt_scene {
            let source = rt_gi::lumen::scene::source::Source { vertices, indices, vertex_at, index_at };
            if let Some(model) = rt_scene::nanite::Model::direct(objects, group, source, materials)
                .and_then(|model| model.stage(s, object_at, source))
            {
                model.publish(s, object_at);
            } else {
                // The upload overwrote these ranges even if it cannot replace
                // the footprint. Retire only this base's previous ray entry.
                s.remove(rt_scene::RtKey::Model(object_at));
            }
        }
        self.set_group_ready(queue, group, true);
    }

    pub fn set_group_ready(&self, queue: &wgpu::Queue, group: u32, ready: bool) {
        self.note_vis_write();
        let at = group as u64 * std::mem::size_of::<GpuLodGroup>() as u64 + 16;
        queue.write_buffer(&self.group_buf, at, bytemuck::bytes_of(&(ready as u32)));
        self.note_group_write(at, bytemuck::bytes_of(&(ready as u32)));
    }

    /// Write the kit maps into the texture arrays (once, when the bake is done).
    pub fn upload_kit(&self, queue: &wgpu::Queue, kit: &KitUpload) -> Result<()> {
        self.upload_kit_layers(queue, kit, 0..kit.layers.len())
    }

    /// Write some layers of the kit maps (spreads the upload over frames).
    pub fn upload_kit_layers(&self, queue: &wgpu::Queue, kit: &KitUpload, layers: std::ops::Range<usize>) -> Result<()> {
        if kit.layers.len() as u32 != self.texture_layers || (kit.res != self.texture_res && !kit.layers.is_empty()) {
            return Err(anyhow!(
                "kit upload of {} layers at {} px does not match the {} x {} px arrays",
                kit.layers.len(),
                kit.res,
                self.texture_layers,
                self.texture_res
            ));
        }
        if layers.clone().any(|layer| self.look.shadow_mask_write(layer as u32)) {
            self.shadow_write("alpha mask", true);
        }
        for layer in layers {
            for (tex, chain) in self.kit_textures.iter().zip(kit.layers[layer].iter()) {
                write_array_layer(queue, tex, layer as u32, chain);
            }
        }
        Ok(())
    }

    /// build the agent renderer over a loaded library (once; later calls are ignored).
    pub fn attach_agents(&self, ctx: &GpuContext, lib: &eo_agents::library::Library) -> Result<()> {
        self.attach_agents_with(ctx, lib, 0)
    }

    /// `attach_agents` with the vehicle tiers' level (`--car-detail`; 0 as `attach_agents`).
    pub fn attach_agents_with(&self, ctx: &GpuContext, lib: &eo_agents::library::Library, car_detail: u8) -> Result<()> {
        if self.agents.get().is_none() {
            let a = agents::AgentsGpu::new(ctx, &self.look, lib, self.sample_count, self.debug_ids, &self.occlusion.late_bgl, car_detail)?; // + the pyramid's layout
            self.ambient.register_vehicles(&a.software_vehicles);
            if let Some(s) = &self.rt_scene {
                if let Some(al) = a.rt_library() {
                    s.set_agent_library(al);
                }
                if let Some(pl) = a.rt_person_library() {
                    s.set_person_library(pl);
                }
                s.attach_skin(&a); // (`--rt-scene-match`) the skin pass; nothing without it
                a.enable_car_rt(s.bind_group_layout()); // (`--car-rt`) the cars' traced pipelines; nothing without it
            }
            if let Some(hp) = &self.hero_probe {
                a.bind_hero_probe(hp.cube_view.clone(), hp.sh_buf.clone()); // (`--npc-hero`)
            }
            let _ = self.agents.set(a);
            self.bind_instance_cc0();
        }
        Ok(())
    }

    /// (the live A/B) A second agent renderer over `lib`, made as `attach_agents_with` makes the
    /// first, for `swap_agents`. The ray-traced scene is not told: its pool keeps the first's models.
    pub fn agents_set(&self, ctx: &GpuContext, lib: &eo_agents::library::Library, car_detail: u8) -> Result<agents::AgentsGpu> {
        let a = agents::AgentsGpu::new(ctx, &self.look, lib, self.sample_count, self.debug_ids, &self.occlusion.late_bgl, car_detail)?;
        if let Some(s) = &self.rt_scene {
            a.enable_car_rt(s.bind_group_layout());
        }
        if let Some(hp) = &self.hero_probe {
            a.bind_hero_probe(hp.cube_view.clone(), hp.sh_buf.clone());
        }
        if self.cc0.is_on() {
            let b = self.cc0.bind();
            a.bind_cc0(&self.look.device, &b, &self.cc0.sampler);
        }
        Ok(a)
    }

    /// (the live A/B) Draw the agents with `set` from the next frame; `set` gets the one drawn
    /// until now. False (nothing swapped) before the first is attached.
    pub fn swap_agents(&mut self, set: &mut agents::AgentsGpu) -> bool {
        let Some(a) = self.agents.get_mut() else { return false };
        std::mem::swap(a, set);
        self.ambient.replace_vehicles(&a.software_vehicles);
        // the light gather's bind group holds the other set's buffers
        self.look.sky.bind_agents(None);
        true
    }

    /// (`--npc-hero`) The hero probe (None without it).
    pub fn hero_probe(&self) -> Option<&people_hero_probe::HeroProbeGpu> {
        self.hero_probe.as_ref()
    }

    /// (`--npc-hero`) Lock the portrait focus to `(focus_m, f_number)`, or `None` to follow
    /// the nearest hero's eyes (under the camera model only).
    pub fn set_portrait_dof_focus(&self, target: Option<(f32, f32)>) {
        self.look.set_portrait_dof(target);
    }

    /// (`--strand-hair`) Upload the cooked `.eohair` strand grooms to the hero renderer.
    pub fn upload_strand_grooms(&self, grooms: &[eo_agents::HeroStrandGroom]) {
        if let Some(a) = self.agents.get() {
            a.upload_hero_strand_grooms(grooms);
        }
    }

    /// build the street prop renderer over a cooked library (once; later calls are ignored).
    pub fn attach_props(&self, ctx: &GpuContext, lib: &props_lib::PropLibrary) -> Result<()> {
        if self.props.get().is_none() {
            let p = props::PropsGpu::new(&self.props_init(ctx), lib)?;
            if let Some(c) = &self.counts {
                p.register_counts(c);
            }
            if let (Some(s), Some(pl)) = (&self.rt_scene, p.rt_library()) {
                s.set_prop_library(pl);
            }
            if let (Some(s), Some(ll)) = (&self.rt_scene, p.take_rt_leaf_library()) {
                s.set_leaf_library(&ll);
                if p.traced_wind_ready() { s.bind_wind_source(p.instance_buffer(), p.traced_wind_bytes()); }
            }
            if let (Some(s), Some(input)) = (&self.rt_scene, p.take_posed_trace()) {
                s.set_posed_fig(input);
            }
            let _ = self.props.set(p);
            self.bind_instance_cc0();
        }
        Ok(())
    }

    /// what building the props renderer off this thread needs.
    pub fn props_init(&self, ctx: &GpuContext) -> props::PropsInit {
        props::PropsInit {
            cluster_views: self.look.cluster_views,
            first_prop_id: self.object_count,
            grove_sources: self.grove_sources.clone(),
            rt_receivers: self.rt_receivers,
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
            main_bgl: self.look.main_bind_group_layout().clone(),
            shadow_views: self.look.shadow_view_buffer().clone(),
            late_bgl: self.occlusion.late_bgl.clone(),
            sample_count: self.sample_count,
            debug_ids: self.debug_ids,
        }
    }

    /// attach a props renderer built elsewhere (once; later calls are ignored).
    pub fn attach_props_gpu(&self, p: props::PropsGpu) {
        if self.props.get().is_none() {
            if let Some(c) = &self.counts {
                p.register_counts(c);
            }
            if let (Some(s), Some(pl)) = (&self.rt_scene, p.rt_library()) {
                s.set_prop_library(pl);
            }
            if let (Some(s), Some(ll)) = (&self.rt_scene, p.take_rt_leaf_library()) {
                s.set_leaf_library(&ll);
                if p.traced_wind_ready() { s.bind_wind_source(p.instance_buffer(), p.traced_wind_bytes()); }
            }
            if let (Some(s), Some(input)) = (&self.rt_scene, p.take_posed_trace()) {
                s.set_posed_fig(input);
            }
            let _ = self.props.set(p);
        }
        self.bind_instance_cc0();
    }

    /// build the sea over its shore field and spectrum (once; later calls are ignored).
    pub fn attach_water(&self, ctx: &GpuContext, init: &water::WaterInit) {
        if self.water.get().is_none() {
            let w = water::WaterGpu::new_with_cache(
                &ctx.device, &ctx.queue, &self.look, &self.occlusion.late_bgl, init,
                self.rt_scene.as_ref().zip(self.radiance_cache.as_ref()),
            );
            if let Some(s) = &self.rt_scene {
                s.set_water_shore(&init.data.field, w.sea_level_y());
            }
            self.look.set_finish_shore(w.shore_field_view(), w.field_frame());
            let _ = self.water.set(w);
        }
    }

    /// build the surf strip over the beaches' strips (once, after the water; drawn with `--surf-strip`).
    pub fn attach_surf(&self, ctx: &GpuContext, strips: &[eo_water::surf_strip::Strip]) -> u64 {
        match self.water.get() {
            Some(w) if self.surf.get().is_none() && surf::enabled() && !strips.is_empty() => {
                let s = surf::SurfGpu::new(&ctx.device, &ctx.queue, &self.look, w, strips);
                let b = s.bytes;
                let _ = self.surf.set(s);
                b
            }
            _ => 0,
        }
    }

    /// build the far terrain over its cooked heightfield (once; later calls are ignored).
    pub fn attach_farshore(&self, ctx: &GpuContext, init: &farshore::FarInit) {
        if self.farshore.get().is_none() {
            let _ = self.farshore.set(farshore::FarShoreGpu::new(&ctx.device, &ctx.queue, &self.look, init));
        }
    }

    /// (`--decals-by-cause`, Priority 6) Attach and populate authored/cause-driven world Mesh Decals.
    /// (`--car-tyre-fx`) The rubber and the puffs to draw from now on (empty: none). Nothing is
    /// made until there is something to draw.
    pub fn set_tyre_fx(&self, ctx: &GpuContext, marks: &[tyre_fx::Mark], puffs: &[tyre_fx::Puff]) {
        if self.tyre_fx.get().is_none() && marks.is_empty() && puffs.is_empty() {
            return;
        }
        self.tyre_fx.get_or_init(|| tyre_fx::TyreFxGpu::new(&ctx.device, look::HDR_FORMAT, self.sample_count)).set(&ctx.queue, marks, puffs);
    }

    pub fn set_mesh_decals(&self, ctx: &GpuContext, decals: &[mesh_decals::MeshDecal]) {
        let md = self.mesh_decals.get_or_init(|| {
            mesh_decals::MeshDecalsGpu::new(&ctx.device, look::HDR_FORMAT, self.sample_count)
        });
        md.set_decals(&ctx.queue, decals);
    }

    /// the far terrain is drawn this frame (attached, single sample, no debug ids).
    pub fn farshore_active(&self) -> bool {
        self.sample_count == 1 && !self.debug_ids && self.farshore.get().is_some()
    }

    /// The water's clock now (s): the time its waves are drawn at (eo-player's boats float on the same sea).
    pub fn water_clock(&self) -> f64 {
        let clock = if self.look.options.water_optics { self.look.sky.world_time() } else { 0.0 };
        self.water.get().map_or(clock, |w| w.clock(clock))
    }

    /// the sea is drawn by the water pass this frame (attached, on, and
    /// on the path it needs: single-sample, no debug ids; its patches are one
    /// instanced indirect draw, so it needs no multi-draw-indirect-count unless
    /// `--no-water-instanced` asks for the earlier rule; with fixed draw slots the
    /// dive preview activates over the wet shore mask); otherwise the flat sea
    /// quad draws as before.
    pub fn water_active(&self) -> bool {
        self.sample_count == 1 && !self.debug_ids && self.water.get().is_some_and(|w| {
            w.on() && (self.compact || w.instanced() || w.fallback_dive())
        })
    }

    /// allocate the street's scanned-set arrays at their size, write
    /// both sets (every mip) and rebind group 0. Returns the bytes allocated.
    pub fn upload_street_maps(&self, ctx: &GpuContext, maps: &eo_assets::street_maps::StreetMaps) -> u64 {
        let layers = maps.albedo.len() as u32;
        let terrain = (layers == 2).then(|| scene::terrain_detail::marin_ground::atlas_mips(maps.res)).flatten();
        let colour_layers = layers + u32::from(terrain.is_some());
        let (a, ab) = texture_array(ctx, "street-albedo", wgpu::TextureFormat::Rgba8UnormSrgb, maps.res, colour_layers);
        let (n, nb) = texture_array(ctx, "street-nra", wgpu::TextureFormat::Rgba8Unorm, maps.res, layers);
        for l in 0..layers as usize {
            write_array_layer(&ctx.queue, &a, l as u32, &maps.albedo[l]);
            write_array_layer(&ctx.queue, &n, l as u32, &maps.nra[l]);
        }
        if let Some(mips) = terrain {
            write_array_layer(&ctx.queue, &a, layers, mips);
        }
        *self.street_textures.lock().unwrap() = [a, n];
        self.rebuild_draw_bgs(&ctx.device);
        ab + nb
    }

    /// write the facade-detail-v1 sheet (every kept level) and rebind
    /// group 0. Returns the bytes allocated.
    pub fn upload_facade_detail(&self, ctx: &GpuContext, detail: &eo_assets::facade_detail::FacadeDetail) -> u64 {
        let tex = facade::FacadeGpu::detail_texture(&ctx.device, &ctx.queue, detail.width, detail.height, &detail.levels);
        *self.facade.detail.lock().unwrap() = tex;
        self.rebuild_draw_bgs(&ctx.device);
        detail.levels.iter().map(|l| l.len() as u64).sum()
    }

    /// (`--glass-reproject`) The panes' mirror-image distances at `size` (made on the first
    /// frame and again on a resize), cleared to 0 in `enc` before the transparent glass draws.
    fn glass_hit_target(&self, bgl: &wgpu::BindGroupLayout, observe_front: bool, size: (u32, u32), depth: &wgpu::TextureView, enc: &mut wgpu::CommandEncoder) -> GlassHit {
        let mut slot = self.glass_hit.lock().unwrap();
        if slot.as_ref().is_none_or(|g| g.size != size || &g.depth != depth.texture()) {
            let counted = self.look.sky.glass_history.counted();
            let view = if counted {
                sky::glass_history::counted_target(&self.look.device, size)
            } else {
                self.look.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("glass-hit"),
                    size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: GLASS_HIT_FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
            };
            let front = observe_front.then(|| rt_scene::lumen_evidence::front::target(&self.look.device,
                wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 }));
            let bg = self.look.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass-hit-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(front.as_ref().unwrap_or(&view)) },
                ][..2 + usize::from(observe_front)],
            });
            *slot = Some(GlassHit { size, depth: depth.texture().clone(), view, front, bg });
        }
        let g = slot.as_ref().unwrap().clone();
        let clear = |view| wgpu::RenderPassColorAttachment {
            view, depth_slice: None, resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        };
        // Packed history covers two full images. The front receiver stays
        // scene-sized, so it cannot share the packed target's render pass.
        let separate = self.look.sky.glass_history.counted() && observe_front;
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("glass-hit clear"),
            timestamp_writes: crate::pass_stamps::stamp("glass-hit clear").render(),
            color_attachments: &[Some(clear(&g.view)), g.front.as_ref().map(clear)]
                [..1 + usize::from(observe_front && !separate)],
            ..Default::default()
        });
        if separate && let Some(front) = &g.front {
            enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass front clear"),
                timestamp_writes: crate::pass_stamps::stamp("glass front clear").render(),
                color_attachments: &[Some(clear(front))],
                ..Default::default()
            });
        }
        g
    }

    /// Bind the same kit maps, palettes and probes for either object buffer.
    fn city_draw_bindings(&self, device: &wgpu::Device, objects: &wgpu::Buffer, facade: &facade::FacadeGpu) -> [wgpu::BindGroup; 2] {
        self.camera_material_bindings(device, objects, facade, None)
    }

    fn camera_material_bindings(&self, device: &wgpu::Device, objects: &wgpu::Buffer, facade: &facade::FacadeGpu, counter_clone: Option<&wgpu::Buffer>) -> [wgpu::BindGroup; 2] {
        let st = self.street_textures.lock().unwrap();
        let kit = [&self.kit_textures[0], &self.kit_textures[1], &self.kit_textures[2]];
        let station_signs_view = self.station_signs.as_ref().map(|(_, v)| v);
        let gltf_maps = &self.gltf_maps;
        [0, 1].map(|f| make_draw_bg(device, &self.draw_bgl, &self.frame_buf, objects, &self._material_buf, kit, &self.kit_sampler, [&st[0], &st[1]], &self.street_sampler, facade, &self.probe.cube_views[f], &self.probe.sampler, &self.probe.lobe_buf, &self.cc0, counter_clone, &self.signs.view, &self.aerial.view, &self.rooms.view, self.rooms.nrd_view(), Some(&self.yards.buf), self.street_sem.buffer(), self.park_margins.as_ref(), self.park_aerial.as_ref(), self.park_pbr4k.as_ref(), station_signs_view, gltf_maps.as_ref()))
    }

    /// rebuild group 0 of the city pass and of the probe face pass
    /// (street sets or the detail sheet arrived). hitch2: both probe front cubes'
    /// variants, so a finished capture only switches the index (no bind group mid-play).
    pub fn rebuild_draw_bgs(&self, device: &wgpu::Device) {
        hitch::mark(hitch::Mark::DrawBindGroups, 1);
        hitch::mark(hitch::Mark::BindGroupCreated, 4);
        let bg = self.city_draw_bindings(device, &self.object_buf, &self.facade);
        if let Some(planet) = &self.planet {
            planet.refresh_bindings(self, device);
        }
        let st = self.street_textures.lock().unwrap();
        let kit = [&self.kit_textures[0], &self.kit_textures[1], &self.kit_textures[2]];
        let station_signs_view = self.station_signs.as_ref().map(|(_, v)| v);
        let gltf_maps = &self.gltf_maps;
        let pbg = [0, 1].map(|f| make_draw_bg(device, &self.draw_bgl, &self.probe.frame_buf, &self.object_buf, &self._material_buf, kit, &self.kit_sampler, [&st[0], &st[1]], &self.street_sampler, &self.facade, &self.probe.cube_views[f], &self.probe.sampler, &self.probe.lobe_buf, &self.cc0, None, &self.signs.view, &self.aerial.view, &self.rooms.view, self.rooms.nrd_view(), Some(&self.yards.buf), self.street_sem.buffer(), self.park_margins.as_ref(), self.park_aerial.as_ref(), self.park_pbr4k.as_ref(), station_signs_view, gltf_maps.as_ref()));
        *self.draw_bg.lock().unwrap() = bg;
        if let (Some(bgl), Some(slot)) = (&self.blend_rt_draw_bgl, &self.blend_rt_draw_bg) {
            let brt = [0, 1].map(|f| {
                make_draw_bg(
                    device,
                    bgl,
                    &self.frame_buf,
                    &self.object_buf,
                    &self._material_buf,
                    kit,
                    &self.kit_sampler,
                    [&st[0], &st[1]],
                    &self.street_sampler,
                    &self.facade,
                    &self.probe.cube_views[f],
                    &self.probe.sampler,
                    &self.probe.lobe_buf,
                    &self.cc0, None,
                    &self.signs.view,
                    &self.aerial.view,
                    &self.rooms.view,
                    self.rooms.nrd_view(),
                    None,
                    self.street_sem.buffer(),
                    None,
                    None,
                    None,
                    station_signs_view,
                    gltf_maps.as_ref(),
                )
            });
            *slot.lock().unwrap() = brt;
        }
        *self.probe_draw_bg.lock().unwrap() = pbg;
        // (`--npc-hero`) the hero probe's faces likewise.
        if let (Some(hp), Some(hp_bgs)) = (&self.hero_probe, &self.hero_probe_draw_bgs) {
            let bgs = [0, 1].map(|f| {
                std::array::from_fn(|face| {
                    make_draw_bg(device, &self.draw_bgl, &hp.frame_bufs[face], &self.object_buf, &self._material_buf, kit, &self.kit_sampler, [&st[0], &st[1]], &self.street_sampler, &self.facade, &self.probe.cube_views[f], &self.probe.sampler, &self.probe.lobe_buf, &self.cc0, None, &self.signs.view, &self.aerial.view, &self.rooms.view, self.rooms.nrd_view(), Some(&self.yards.buf), self.street_sem.buffer(), self.park_margins.as_ref(), self.park_aerial.as_ref(), self.park_pbr4k.as_ref(), station_signs_view, gltf_maps.as_ref())
                })
            });
            *hp_bgs.lock().unwrap() = bgs;
        }
    }

    /// Upload the 10-layer true-4K park PBR texture arrays (`@group(0)` bindings `38..40`,
    /// strictly gated under `sf.park_aaa`) and rebind Group 0. Returns allocated VRAM bytes (`0`
    /// when `sf.park_aaa` is off, `layers` is empty, BC compression is unavailable, or already uploaded).
    pub fn attach_park_pbr4k(&mut self, ctx: &GpuContext, layers: &[park_pbr4k::ParkPbr4kLayer]) -> Result<u64> {
        let Some(pbr4k) = &self.park_pbr4k else {
            return Ok(0);
        };
        let bytes = pbr4k.upload(ctx, layers)?;
        if bytes > 0 {
            self.bytes.textures += bytes;
            self.rebuild_draw_bgs(&ctx.device);
        }
        Ok(bytes)
    }

    /// Allocate the per-vertex streetscape layout semantics buffer (`--streetscape-look`)
    /// matching `arena` and rebind group 0. Returns bytes allocated (0 if already attached).
    pub fn attach_street_semantics(&self, ctx: &GpuContext, arena: street::StreetArena) -> u64 {
        let b = self.street_sem.attach(&ctx.device, &ctx.queue, arena);
        if b > 0 {
            self.rebuild_draw_bgs(&ctx.device);
        }
        b
    }

    /// allocate the CC0 arrays, tables and decal buffers (when the adapter
    /// has BC compression) and rebind group 0. Returns the bytes allocated.
    pub fn attach_cc0(&self, ctx: &GpuContext) -> u64 {
        if !ctx.bc || self.cc0.attached() {
            return 0;
        }
        let b = self.cc0.attach(&ctx.device, self.material_count as usize);
        self.cc0.clear_headers(&ctx.queue);
        self.rebuild_draw_bgs(&ctx.device);
        b
    }

    /// Writes the CC0 tables again while the game runs (the lab's A/B of a set). `false`: the
    /// tables are not attached.
    pub fn cc0_write_tables(&self, queue: &wgpu::Queue, mats: &[u8], layers: &[u8]) -> bool {
        let Some((mats_buf, layers_buf)) = self.cc0.table_buffers() else { return false };
        self.cc0.clear_height_max(queue); // (`--hex-weight-skip`) other scans now
        queue.write_buffer(mats_buf, 0, mats);
        queue.write_buffer(layers_buf, 0, layers);
        true
    }

    /// (`--hex-weight-skip`) The largest height of each loaded scan, by layer.
    pub fn cc0_height_max(&self, queue: &wgpu::Queue, most: &[(u32, f32)]) {
        self.cc0.write_height_max(queue, most);
    }

    /// every layer is written: the tables, the switch, and the arrays bound in group 0.
    pub fn cc0_finish(&self, queue: &wgpu::Queue, mats: &[[f32; 4]], layers: &[[f32; 4]]) {
        self.cc0.finish(queue, mats, layers);
        self.rebuild_draw_bgs(&self.look.device);
        self.bind_instance_cc0();
    }

    /// (`--texture-stream`) Write one material layer's mip-tail cell into the resident 8x8 tail atlas slice.
    pub fn cc0_write_stream_tail(&self, queue: &wgpu::Queue, layer: usize, set: &eo_assets::cc0::CookedSet) {
        self.cc0.write_stream_tail(queue, layer, set);
    }

    /// Share the resident arrays with both instance libraries, whichever finishes first.
    fn bind_instance_cc0(&self) {
        if !self.cc0.is_on() {
            return;
        }
        let b = self.cc0.bind();
        if let Some(p) = self.props.get() {
            p.bind_cc0(&self.look.device, &b, &self.cc0.sampler);
        }
        if let Some(a) = self.agents.get() {
            a.bind_cc0(&self.look.device, &b, &self.cc0.sampler);
        }
        self.groundcover.bind_lawn_cc0(&self.look.device, &b.mat, &self.cc0.sampler);
    }

    /// the runtime switches (`facade::RUN_*`).
    pub fn set_facade_flags(&self, flags: u32) {
        self.facade_flags.store(flags, std::sync::atomic::Ordering::Relaxed);
    }

    /// Overwrite one object's material on the GPU only (tests: a planted swap).
    pub fn debug_set_object_material(&self, queue: &wgpu::Queue, object: u32, material: u32) {
        self.note_vis_write();
        let at = object as u64 * std::mem::size_of::<GpuObject>() as u64 + 44;
        queue.write_buffer(&self.object_buf, at, bytemuck::bytes_of(&material));
        self.note_direct_object_write(at, bytemuck::bytes_of(&material));
    }

    /// Upload this frame's camera (two small uniform writes; the only
    /// per-frame CPU data).
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera) {
        self.update_with(queue, cam, UpdatePurpose::Draw);
    }

    /// Pump the camera, residency and uploads when no draw will be encoded.
    /// Call update again before drawing. An upload tick owns no bounded lists.
    pub fn update_streaming(&self, queue: &wgpu::Queue, cam: &Camera) {
        self.update_with(queue, cam, UpdatePurpose::Stream);
    }

    /// turn the two-phase occlusion cull on or off (from the next
    /// `update`). Off, or without the compacted lists, frames draw as before.
    pub fn set_occlusion(&self, on: bool) {
        self.occlusion_enabled.store(on && self.compact, std::sync::atomic::Ordering::Relaxed);
    }

    /// whether the next `update` turns occlusion on.
    pub fn occlusion_on(&self) -> bool {
        self.occlusion_enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn update_with(&self, queue: &wgpu::Queue, cam: &Camera, purpose: UpdatePurpose) {
        if !matches!(purpose, UpdatePurpose::CullReadback) {
            settled_uniforms::frame(self.look.render_size());
            indirect_calls::frame();
        }
        icb_draws::frame(); // (`--icb-draws`) its lab toggle, for every view's next frame
        let occlusion = !matches!(purpose, UpdatePurpose::CullReadback) && self.occlusion_on();
        if let Some(vt) = self.cc0.active_vt() { vt.stamp(queue); }
        // (`--dynamic-res`) Publish this frame's quantized active sub-rect before any pass
        // reads `look.render_size()`, jitter, `LookUniform::drs_cur`, `skyu.drs`, or MIP bias.
        let drs_active = if self.look.drs_active() {
            let active = self.drs.lock().unwrap().active_dims(self.look.out_size());
            self.look.sky.set_active_render_size(active);
            self.look.set_drs_active_size(active, (0, 0));
            Some(active)
        } else {
            if look::shader_features().drs {
                self.look.sky.set_active_render_size((0, 0));
                self.look.set_drs_active_size((0, 0), (0, 0));
            }
            None
        };
        if let Some(md) = self.mesh_decals.get().filter(|m| m.count() > 0 && pbr_pipeline::decals_by_cause()) {
            let (sun_dir, sun_col, amb_col) = self.look.decal_light();
            md.update_frame(queue, cam.view_proj(), cam.eye, sun_dir, sun_col, amb_col);
        }
        if let Some(fx) = self.tyre_fx.get().filter(|f| f.live()) {
            let (sun_dir, sun_col, amb_col) = self.look.decal_light();
            fx.update_frame(queue, cam.view_proj(), cam.eye, sun_dir, sun_col, amb_col);
        }
        let city_view = self.planet.is_none();
        if let Some(c) = &self.cluster_draw {
            if city_view {
                c.update(queue, cam, self.look.render_size().1);
            } else {
                c.park();
            }
        }
        let (prev_ug, ug) = if self.planet.is_some() {
            self.look.sky.outside_city()
        } else {
            self.look.sky.eval_underground(cam.eye, &frustum_planes(cam.view_proj()).map(|p| p.to_array()))
        };
        let inland = self.water.get().filter(|w| self.planet.is_none() && self.look.options.wave_optics && !ug.below_street && w.on() && !self.debug_ids && self.sample_count == 1)
            .and_then(|w| w.inland_view(cam));
        let eff_water_active = self.planet.is_none() && (self.water_active() || inland.is_some()) && !ug.below_street;
        self.look.set_shadows_suppressed(ug.deep_enclosed || self.planet.is_some());
        if self.planet.is_none() && !self.compact && let Some(w) = self.water.get() {
            w.locate_fallback_dive(cam, inland.is_some());
        }
        if !city_view {
            // A regional eye is in a different tangent frame. Freeze city bounds
            // and recover them once from the returning SF camera, even if the
            // two local eye positions happen to be identical.
            if let Some(c) = &self.counts && self.last_view.lock().unwrap().take().is_some() {
                c.force_full();
            }
            if self.bounded {
                // Guarded lists don't use the count emulation's recovery.
                // Their previous samples may predate streamed city changes.
                self.draw_bounds.lock().unwrap().park();
            }
        } else if let Some(c) = &self.counts {
            // a cut (the camera moved CUT_M or turned past CUT_COS since the last
            // update): recover bounds for the new view while read-backs catch up.
            // Also recover when leaving `no_sky_portal` (underground roof cut lifted).
            let fwd = cam.forward();
            let writes = self.vis_writes() + self.occlusion.resets();
            let added = self.vis_added();
            let mut last = self.last_view.lock().unwrap();
            if (prev_ug.no_sky_portal && !ug.no_sky_portal)
                || (prev_ug.deep_enclosed && !ug.deep_enclosed)
                || last.is_some_and(|(p, _, _)| p.eye.distance(cam.eye) > COUNT_CUT_M || p.forward().dot(fwd) < COUNT_CUT_COS)
            {
                c.force_full();
            }
            // what changed since the last update (the motion-aware bounds).
            let step = last.map(|(p, seen_w, seen_a)| {
                let lens_ok = same_lens(&p, cam);
                let quiet = seen_w == writes && seen_a == added && lens_ok;
                let stream_added = if !quiet && seen_w == writes && lens_ok {
                    Some(added.saturating_sub(seen_a).min(u32::MAX as u64) as u32)
                } else {
                    None
                };
                counted::ViewStep {
                    turn: view_turn(&p, cam),
                    step: p.eye.distance(cam.eye),
                    quiet,
                    stream_added,
                    occlusion: occlusion && self.compact,
                }
            });
            *last = Some((*cam, writes, added));
            drop(last);
            c.begin_frame(step); // the emulated lists' bounds for this frame, from the counts read back
            if let Some(b) = &self.city_bins { b.begin_frame(&self.queue); }
            if self.probe_grid.active(&self.look) {
                if self.probe.take_face_overflow() {
                    self.probe_grid.redo(); // the grid's face missed objects: capture again (lighting)
                }
            } else {
                self.probe.recapture_if_overflowed();
            }
        }
        if city_view {
            self.observe_view(cam, None); // the streamers' view (unjittered)
        }
        // (the bounded draws) the guards' ring margins follow the camera's speed (bounds.rs).
        let ring_margin = if city_view && self.bounded {
            let speed = {
                let mut b = self.draw_bounds.lock().unwrap();
                let step = b.motion.0.map(|e| e.distance(cam.eye)).unwrap_or(0.0);
                let s = if step.is_finite() && step < bounds::JUMP_M { step.max(b.motion.1 * 0.9) } else { 0.0 };
                b.motion = (Some(cam.eye), s);
                s
            };
            self.look.set_guard_move(bounds::move_margin(speed, look::SHADOW_GUARD_MOVE_M));
            bounds::move_margin(speed, bounds::RING_MOVE_M)
        } else {
            0.0
        };
        // the coming frame's sub-pixel jitter (TAA / TAAU); every view of the frame goes through it.
        let lamp_agents = self.agents.get().filter(|_| city_view).map(|a| if a.enabled() { a.count() } else { 0 });
        self.look.sky.begin_frame(self.look.render_size(), lamp_agents);
        let temporal = self.look.sky.jitter();
        let cameras = FrameCameras::new(cam, temporal);
        let cam = &cameras.sampled;
        let mapped_ocean = self.ocean_life.get().filter(|_| self.planet.is_none()).map(|ocean| ocean.update(queue, cam, self.water_clock(), self.water.get().and_then(|w| w.canopy_map.as_ref()), &self.look));
        // stage L5 (the cinematic look): the sea's "all fogged" test reads the fog in use
        // (the volume's aerial perspective pushes the range fog to 2e7 m), and the far
        // terrain hears when the sea pass is skipped so it draws the water there itself.
        let cine_world = self.look.options.look.is_cinematic() && farshore::world_edge_on();
        // (and stands down for distance past `CINEMATIC_SEA_LOD_M`, the far terrain drawing the water then)
        let cine_fog_far = if cine_world { self.look.fog_far_in_use().min(water::CINEMATIC_SEA_LOD_M) } else { 0.0 };
        if self.planet.is_none() && !ug.no_sky_portal
            && let Some(f) = self.farshore.get().filter(|_| self.farshore_active())
        {
            let skipped = cine_world && eff_water_active && water::sea_fogged(cam, cine_fog_far);
            f.update(queue, cam, eff_water_active && !skipped, cine_world, skipped); // the far terrain's nodes and camera (jittered, as the city), and where the sea is drawn
        }
        self.occlusion_frame.store(occlusion, std::sync::atomic::Ordering::Relaxed); // occlusion
        let vp = cam.view_proj();
        let planes = frustum_planes(vp).map(|p| p.to_array());
        *self.last_frustum.lock().unwrap() = Some(planes);
        *self.last_eye.lock().unwrap() = cam.eye.to_array();
        if let Some(planet) = &self.planet {
            planet.update_clusters(queue, planes, cam.eye.to_array());
            planet.update_plants(self, queue, &cameras); // (`--planet-trees`)
            planet.update_glass(queue, cam.eye, self.look.decal_light().0);
        } else {
            self.facade.update_glass(queue, None, cam.eye, self.look.decal_light().0);
        }
        if let Some(m) = &self.model_lods && m.frame(queue, self.look.out_size().1) {
            self.shadow_write("model levels", true);
        }
        let reach = if city_view { self.reach.frame(self.look.out_size().1, cam.fov_y_deg) } else { self.reach.now() };
        if let Some(h) = self.hlod.get() {
            h.set_reach(reach);
        }
        let params = CullParams {
            planes,
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, TERRAIN_LOD_DISTANCE_M],
            object_count: self.object_count,
            compact: self.compact as u32,
            group_count: self.group_count,
            blend_base: self.object_count,
            blend_first: self.blend_first,
            hlod_enter: self.hlod_enter_m * reach,
            hlod_exit: self.hlod_exit_m * reach,
            volume_classes: u32::from(self.volume_classes),
            kit: self.kit_radii.map(|r| r * reach),
            street: self.street_radii,
            view_proj: vp.to_cols_array_2d(),                           // occlusion
            occ: [
                occlusion as u32,
                2 * self.object_count,
                (self.water_active() || ug.below_street) as u32,
                (match &self.class_pipelines {
                    None => 0u32,
                    Some(cp) => 1u32 | (u32::from(cp.special.is_some()) << 1) | (u32::from(cp.glass.is_some()) << 2),
                }) | (u32::from(crate::pbr_pipeline::screen_cull()) << 3),
            ], // occlusion; z = the flat sea quad stands down; w = the city's classes bitmask (bit 0 split, bit 1 special, bit 2 glass)
            // (the bounded draws) the guards: the widened frustum, the ring's reach, the near sphere, on.
            // w: underground roof cutoff (0 = disabled; non-zero = reject objects with o.min.y > guard.w).
            wide: if self.bounded { frustum_planes(bounds::ViewKey::widened(cam).view_proj()).map(|p| p.to_array()) } else { [[0.0; 4]; 6] },
            guard: [cam.far + ring_margin, bounds::NEAR_M, self.bounded as u32 as f32, self.look.sky.underground_roof_cut_y()],
            reach: [reach, 0.0, 0.0, 0.0],
        };
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().begin_frame();
        }
        // (`--keep-sun-pages`) what this frame's LOD pass decides with
        if let Some(b) = self.shadow_casters.as_ref().filter(|_| shadow_bounds::keep::on()) {
            let rules = &eo_landmarks::LandmarksJs::get().rules;
            b.lock().unwrap().set_view(shadow_bounds::keep::View {
                eye: [cam.eye.x, cam.eye.y, cam.eye.z],
                kit: self.kit_radii.map(|r| r * reach),
                street: self.street_radii,
                hlod: [self.hlod_enter_m * reach, self.hlod_exit_m * reach],
                landmark: [rules.near_m as f32 * reach, rules.hysteresis_m as f32],
            });
        }
        // (no multi-draw-indirect-count) the blocks of slots this frame's cull can fill.
        *self.frame_ranges.lock().unwrap() = self.ranges.as_ref().map(|r| {
            let mut r = r.lock().unwrap();
            r.begin_frame();
            let opaque = r.camera_opaque(&planes, !self.water_active());
            let blend = draw_ranges::shift(&r.camera_blend(&planes), self.blend_first);
            (opaque, blend)
        });
        if let Some(h) = self.hlod.get() {
            h.set_counted_active(!ug.no_sky_portal);
            if !ug.no_sky_portal {
                h.update(queue, vp, planes, cam.eye); // the far layer's cull, the same camera
                if self.bounded {
                    h.set_guard(queue, frustum_planes(bounds::ViewKey::widened(cam).view_proj()).map(|p| p.to_array()), cam.far + ring_margin);
                }
            }
        }
        if !ug.no_sky_portal
            && let Some(l) = self.hlod_lights.get()
        {
            l.update(queue, cam.fov_y_deg, self.look.render_size().1, true); // stage 3
        }
        if let Some(c) = self.far_cars.get() {
            c.update(queue, cam.fov_y_deg, self.look.render_size().1, self.look.sky.world_time(), self.look.time_of_day());
        }
        if let Some(t) = self.hlod_trees.get() {
            t.set_counted_active(!ug.no_sky_portal);
            if !ug.no_sky_portal {
                t.update(queue, true, vp, planes, cam.eye); // stage 4, its blocks culled with the same camera
                if self.bounded {
                    t.set_guard(queue, frustum_planes(bounds::ViewKey::widened(cam).view_proj()).map(|p| p.to_array()), cam.far + ring_margin);
                }
            }
        }
        // A fixed afternoon sun from the south-west, for readability only.
        let sun = glam::Vec3::new(-0.45, 0.75, 0.48).normalize();
        let probe_on = self.planet.is_none() && self.compact && self.facade_flags.load(std::sync::atomic::Ordering::Relaxed) & facade::RUN_PROBE != 0; // facade
        let surface_flags = planet::surface_flags(
            self.facade_flags.load(std::sync::atomic::Ordering::Relaxed) | facade::grime_bits(self.look.options.grime)
                | facade::street_life_bits(self.look.options.street_life) | facade::track_run_bits(),
            self.planet.is_some(),
            self.planet_scene().is_some_and(|s| s.buildings.rooms) && rooms::real_windows(), // (`--real-windows`)
        );
        let frame = FrameUniform {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).to_array(),
            sun_dir: sun.extend(0.0).to_array(),
            sun_color: [1.0, 0.96, 0.9, 0.0],
            ambient_sky: [0.32, 0.36, 0.42, 0.0],
            // where the front probe cube was captured (w 1 in use).
            probe_info: match (self.probe.front().1, probe_on) {
                (Some(p), true) => [p.x, p.y, p.z, 1.0],
                _ => [0.0; 4],
            },
            copy_step: [if self.multiplier > 1 { scene::COPY_STEP_M } else { 0.0 }, surface_flags as f32, 0.0, self.frame_cc0_bits() as f32], // y = switches (+ the weathering and street-life levels, none by default); w = its switches
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame));
        uniform_dump::note("frame", bytemuck::bytes_of(&frame));
        // the probe's face for this frame (compacted lists only).
        if self.planet.is_none() {
            let sky_up = self.look.frame().sky_irradiance_up;
            let probe_eye = if self.look.options.cove_detail && self.water_active() {
                self.water.get().map_or(cam.eye, |w| w.cove_reflection_eye(cam.eye))
            } else { cam.eye };
            let _span = hitch::span(hitch::Phase::ProbeUpdate);
            // (lighting) the probe grid captures in the single probe's place while it is on;
            // with far shadows or the grid, a camera jump starts a capture under way again
            // (its six faces lit under one camera's cascades and far map: no seam where they meet).
            let interior_probes_live = self.look.options.interior_volumes && self.probe_grid.has_interior_probes_near(cam.eye);
            let grid = self.probe_grid.active(&self.look) || interior_probes_live;
            let cut = self.probe_grid.observe_eye(cam.eye);
            let l = self.look.options.lighting;
            if cut && (l.far_shadows > 0 || l.probe_grid > 0) {
                self.probe.restart_capture_at(probe_eye);
            }
            self.probe.update(queue, probe_eye, self.look.time_of_day(), sky_up, probe_on && !grid && !ug.no_sky_portal, bytemuck::cast_ref(&frame));
            self.probe_grid.update(self, queue, cam, bytemuck::cast_ref(&frame), probe_on && (!ug.below_street || interior_probes_live), cut);
            // (`--npc-hero`) the hero probe round the eye, and only while a hero is drawn (they stand within the live-pose
            // radius of it; without one nothing reads the probe). The eye moves smoothly where the
            // nearest hero jumps from one person to the next, which recaptured a face every frame.
            if let Some(hp) = &self.hero_probe {
                let on = self.agents.get().is_some_and(|a| a.hero_probe_anchor(cam.eye).is_some());
                hp.update(queue, cam.eye, self.look.time_of_day(), sky_up, on, bytemuck::cast_ref(&frame));
            }
        }
        // the rig is solved for the probe's measured transfer (keyFillBalance
        // with `bakedProbeDiffuseYield(model, transfer)`), else the JS fallback yield.
        let yield_on = self.facade_flags.load(std::sync::atomic::Ordering::Relaxed) & facade::RUN_PROBE_YIELD != 0;
        self.look.set_transfer(if frame.probe_info[3] > 0.5 && yield_on { self.probe.stats().transfer } else { None });
        // the lighting additions' CPU side, before the look's uniform takes their `lx` rows.
        // Regional coordinates are relative to a different tangent origin.
        // Never move an SF volume, shadow window or exposure zone to that eye.
        if city_view {
            self.ambient.update(self, queue, cam);
            self.light_shadow.update(self, queue);
            if !ug.no_sky_portal {
                self.far_shadow.update(self, queue, cam, frame.copy_step[0]);
            }
        }
        if let Some(s) = self.structures.get().filter(|s| city_view && s.has_bores()) {
            let bore = s.eye_bore_depth(cam.eye);
            self.look.sky.set_bore(bore, true); // a tunnel's bore (`--tunnels`): its exposure and lamps
            self.look.set_bore_depth(bore);
        } else {
            self.look.set_bore_depth(None);
            if !city_view { self.look.sky.set_bore(None, false); }
        }
        if !city_view {
            self.look.sky.set_dive(false);
        } else if let Some(w) = self.water.get() {
            // (water-look, `--dive-meter`) under the water the exposure is the dive's own meter's (sky.rs `set_dive`)
            let submerged = || inland.map_or_else(
                || w.eye_submerged(cam, mapped_ocean.as_ref().map(|v| v.wet)),
                |lake| self.look.options.water_optics && self.look.options.dive_exposure && lake.submerged(cam),
            );
            self.look.sky.set_dive(water::uw_fx_on(water::UW_FX_METER) && submerged());
        }
        self.look.set_garage_indoor(if city_view { garage_lights::eye_indoor_share(cam.eye.to_array()) } else { 0. });
        // (`--npc-hero` under the camera model) the portrait focus on the nearest hero's eyes.
        if look::shader_features().portrait_dof {
            self.look.set_portrait_dof_auto(self.agents.get().filter(|_| city_view).and_then(|a| a.nearest_hero_eye_dist(cam.eye)).map(people_hero::portrait_dof_params));
        }
        // (`--real-tide`, WA2) the still water's level from the tide station's harmonics at the
        // clock's instant, before anything this frame reads the sea's level (liquid, sea, surf)
        eo_water::tide::set_clock(eo_look::sun::day_of_year(), self.look.time_of_day());
        // Unified camera-local 2D liquid SWE solver & phase memory: update before `look.update`
        // so `Look.lx[24..26]` carries this frame's window origin and active flags.
        {
            let wx = self.look.sky.weather();
            let storm = ((wx.severity - 2.0) / 2.0).clamp(0.0, 1.0) as f32;
            let rain = (wx.rain_mm_h / 8.0).clamp(0.0, 1.0) as f32;
            let wind_xz = [wx.wind[0] as f32, wx.wind[1] as f32];
            let swell_hs = self.water.get().and_then(|w| w.plan()).map(|p| p.state.swell.hs as f32).unwrap_or(1.8);
            let clock = self.water_clock().max(self.look.sky.world_time());
            let boat_impulses = self.water.get().map(|w| w.hull_impulses()).unwrap_or_default();
            let micro = city_view && self.look.options.liquid_micro && look::shader_features().liquid_micro;
            let fill = (micro && rain > 0.0 && pbr_pipeline::standing_water()).then(|| self.look.sky.inlet_fill(&wx));
            self.liquid.configure_micro(micro, fill);
            let lq_rows = self.liquid.update(
                queue,
                cam,
                city_view && self.look.options.liquid_physics && look::shader_features().liquid_physics,
                clock,
                storm,
                rain,
                wind_xz,
                swell_hs,
                &boat_impulses,
            );
            self.look.set_lighting_params(look::LX_LIQUID_0, &lq_rows);
        }
        window_openings::stand_at(self.planet_scene().map(|s| &s.frame));
        self.look.update_in_region(queue, cam, frame.copy_step[0], self.planet.is_some());
        // photo mode (nothing without a photo set), after the look: this frame's exposure and bloom.
        let out_size = self.look.out_size();
        self.photo_mode.update(queue, cam, out_size, self.look.post_bloom(), self.look.sky.drawn_exposure().unwrap_or(1.0));
        // Pure-WGSL compute CMAA2 spatial anti-aliasing (lazy-initialized on first live use).
        if self.look.cmaa2_active() {
            let pass = self.cmaa2.get_or_init(|| cmaa2::Cmaa2Pass::new(&self.look.device));
            pass.update(
                queue,
                out_size,
                cmaa2::Cmaa2Params { enabled: true, exposure: self.look.current_exposure(), ..Default::default() },
            );
        } else if let Some(pass) = self.cmaa2.get() {
            pass.update(queue, out_size, cmaa2::Cmaa2Params { enabled: false, ..Default::default() });
        }
        // Pillar 5 subtle real-time gameplay DoF & per-pixel Motion Blur (suppressed while Photo Mode is active;
        // also suppressed inside moving finished lift cars so static-world reprojection never smears the cab, and
        // when standing right in front of an open lift doorway so half-res near-DoF never blurs the doorway frame).
        let photo_active = self.photo_mode.active();
        let lift_eye_w = if city_view { crate::lift_car::eye_weight(cam.eye).0 } else { 0. };
        let lift_door_w = if city_view { crate::lift_car::near_doorway_weight(cam.eye) } else { 0. };
        if let Some(dof) = &self.dof {
            let nightness = eo_sky::night::nightness(self.look.frame().model.sun.altitude_deg) as f32;
            let enabled = !photo_active && self.look.options.sky.dof && lift_door_w <= 0.15;
            let indoor_crisp = city_view && self.look.options.house_cycles_pbr
                && self.look.in_interior_volume([cam.eye.x as f32, cam.eye.y as f32, cam.eye.z as f32]);
            dof.update(queue, cam, out_size, nightness, dof::DofParams { enabled, nightness, indoor_crisp, ..Default::default() });
        }
        if let Some(mb) = &self.motion_blur {
            let enabled = !photo_active && self.look.options.sky.motion_blur && lift_eye_w <= 0.5;
            let taps = if self.look.options.photo_finish >= 2 || self.look.options.lighting.lit_fog >= 2 {
                motion_blur::TAPS_HYPER
            } else {
                motion_blur::TAPS_HIGH
            };
            let shutter_scale = motion_blur::shutter_scale();
            mb.update(queue, cam, out_size, motion_blur::MotionBlurParams { enabled, taps, shutter_scale, ..Default::default() });
            if let Some(t) = self.agents.get().and_then(|a| a.turning.as_ref()).filter(|_| enabled) {
                mb.set_wheels(queue, &t.wheels(cam, out_size));
            }
        }
        if let Some(r) = &self.ranges {
            // each cascade's list in the blocks its cull can fill (look.rs `encode_shadows_with`).
            let (planes, mask) = self.look.shadow_cull_planes();
            let mut r = r.lock().unwrap();
            // (a cascade not refreshed this frame draws no pass)
            self.look.set_shadow_ranges(Some([0, 1, 2].map(|c| if mask & (1 << c) != 0 { r.shadow(&planes[c * 6..c * 6 + 6]) } else { vec![] })));
        }
        // no probe face on a frame that refreshes the middle or far
        // cascade or streams a large upload; the face waits for the next frame.
        let uploaded = self.frame_upload_bytes.swap(0, std::sync::atomic::Ordering::Relaxed);
        let fx = self.facade_flags.load(std::sync::atomic::Ordering::Relaxed);
        // (and none on a frame that draws a tile of the far sun shadow map, lighting)
        let defer_probes = fx & facade::RUN_PROBE_DEFER != 0
            && (self.look.encoded_shadow_mask() & 0b110 != 0 || uploaded >= PROBE_DEFER_UPLOAD_BYTES || self.far_shadow.draws_this_frame());
        if defer_probes {
            if self.look.options.lighting.smooth_time {
                // the hour moving: never more than PROBE_DEFER_MAX frames in a row.
                self.probe.defer_this_frame_within(smooth_time::PROBE_DEFER_MAX);
            } else {
                self.probe.defer_this_frame();
            }
            // the probe grid's face by the same rules (lighting; nothing to move while it is off).
            self.probe_grid.defer(self.look.options.lighting.smooth_time.then_some(smooth_time::PROBE_DEFER_MAX));
        }
        // Defer hero-probe re-captures on heavy cascade/probe frames (cold start is never deferred).
        if let Some(hp) = &self.hero_probe
            && (defer_probes || self.probe.job().is_some() || self.probe_grid.draws_this_frame())
        {
            hp.defer_this_frame();
        }
        if city_view && self.bounded {
            if matches!(purpose, UpdatePurpose::Stream) {
                // Residency may change while no draw can publish new counts.
                // Retire the prior plan once, including late callbacks. Only
                // planned draws advance the monotonic feedback stamp.
                self.draw_bounds.lock().unwrap().park();
            } else {
                self.plan_bounds(queue, &cameras, occlusion, ring_margin);
            }
        }
        if !city_view && let Some(p) = self.props.get() { p.park_grove_trace(); }
        if city_view && let Some(a) = self.agents.get() {
            a.set_camera_late(occlusion && self.compact && fx & facade::RUN_AGENT_HZB != 0); // the camera view against this frame's pyramid
            a.set_cc0_run(self.cc0.run_bits());
            a.update(queue, cam, &self.look, 0.0); // agents
            // Forward the sample actually added above. Sky update may have
            // since changed depth validity for the next frame.
            a.update_hero(queue, cam, &self.look, self.look.sky.world_time(), temporal);
        }
        if city_view && let Some(p) = self.props.get() {
            p.set_cc0_run(self.cc0.run_bits()); // the tree basins' soil scan
            let view = self.rt_scene.as_ref().map(|s| (s, self.agents.get(), cam.eye));
            p.update_with_cameras(queue, &cameras, &self.look, occlusion && self.compact, ug.no_sky_portal, view); // props
            if let Some(grove) = p.local_shadow_grove() {
                self.light_shadow.update_grove(queue, grove, &self.look.sky);
            }
        }
        if city_view && !ug.no_sky_portal {
            self.groundcover.update(queue, cam, &self.look, occlusion && self.compact, self.structures.get().map(|s| s.world()));
            if let Some(hr) = &self.hybrid_rooms {
                hr.update(queue, vp, cam.eye);
            }
        }
        if let Some(w) = self.water.get() {
            // the grid, the clock, the gate, the uniforms (the probe as the mirror's fallback).
            let probe = (frame.probe_info[3] > 0.5).then(|| glam::Vec3::new(frame.probe_info[0], frame.probe_info[1], frame.probe_info[2]));
            let wx = self.look.sky.weather(); // the sea state follows the hour and the weather
            // (continuous weather) the sea's plan on the sustained wind: a wind sea's spectrum is
            // set by the mean wind U10 (JONSWAP, Hasselmann et al. 1973, Dtsch. Hydrogr. Z. A8(12);
            // the mean over 10 min, the gust a 3 s peak: WMO-No. 8, 2018, vol. I ch. 5), not by
            // the schedule's 11 and 30 s gust, which re-planned the sea every few seconds
            let (wind, _) = crate::sky::clock_wind(&self.look.sky.options(), &wx);
            w.set_sea(Some(water::SeaInput::Weather { hour: self.look.time_of_day(), wind, severity: wx.severity }));
            let clock = if self.look.options.water_optics { self.look.sky.world_time() } else { 0.0 };
            w.set_south_reach(if cine_world { water::CINEMATIC_SOUTH_REACH_M } else { 0.0 }); // stage L5
            let fog_far = if cine_world { cine_fog_far } else { self.look.frame().aerial.far as f32 };
            if look::shader_features().drs {
                w.set_active_size(drs_active);
            }
            w.update_at_time(queue, cam, probe, eff_water_active, fog_far, clock, mapped_ocean, inland);
        }
        if let Some(s) = self.surf.get() {
            let swell_hs = self.water.get().and_then(|w| w.plan()).map(|p| p.state.swell.hs as f32).unwrap_or(1.8); // the swell's Hs scales the incoming surf
            s.update(queue, cam, eff_water_active, 0.0, swell_hs); // the strips in view, their columns
        }
        if let Some(s) = self.structures.get() {
            s.update(queue, cam); // grade-separated roads (their near level streams with the app's uploads)
        }
        // When `probe_grid` owns face captures, synchronize the shared `probe` face list's
        // count-emulation active flag AFTER `probe_grid.update` and `probe_grid.defer` so Metal
        // count emulation reads back & bounds `encode_face_into` instead of issuing full-capacity
        // indirect draws on every `probe_face` frame.
        if self.probe_grid.active(&self.look) {
            self.probe.set_counted_active(self.probe_grid.draws_this_frame());
        }
        if city_view && let Some(counts) = &self.counts {
            counts.prepare_recovery(queue, |enc, camera_only| {
                // Without the depth test the city's opaque count bounds both
                // partitions, even if all visibility changes in this frame.
                let mut conservative = params;
                conservative.occ[0] = 0;
                queue.write_buffer(&self.cull_params_buf, 0, bytemuck::bytes_of(&conservative));
                if camera_only {
                    // The object cull appends city commands before Nanite
                    // assembles their geometry. Only the counters are needed.
                    enc.clear_buffer(&self.counter_buf, 0, None);
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("city draw count recovery"),
                        timestamp_writes: crate::pass_stamps::stamp("city draw count recovery").compute(),
                    });
                    self.cull_city_objects(&mut pass);
                    return;
                }
                self.encode_cull(enc, false, None);
                // every cascade, not only the ones this frame refreshes (look::RecoveryCascades,
                // `--no-recovery-cascades`); with the sun's shadows off or held off deep
                // underground (`set_shadows_suppressed`) the mask is 0 and no cascade is culled.
                self.look.encode_shadow_recovery_cull(queue, enc);
                if !ug.no_sky_portal {
                    self.far_shadow.encode_recovery_cull(self, enc); // the far sun shadow map's lists (lighting)
                }
                // the single probe's face list only on a frame that draws one of its faces (the grid captures its own)
                if !self.probe_grid.active(&self.look) && self.probe.job().is_some() {
                    self.probe.encode_face_cull(enc, None);
                }
            });
            // the frame's shadow-cull uniform back where the recovery wrote its own
            self.look.restore_shadow_cull(queue);
        }
        if city_view {
            queue.write_buffer(&self.cull_params_buf, 0, bytemuck::bytes_of(&params));
        }
    }

    /// the bounded lists' read-back and this frame's bounds (once a frame, after
    /// the look, the probe and the shadows chose what the coming encode draws).
    fn plan_bounds(&self, queue: &wgpu::Queue, cameras: &FrameCameras<'_>, occlusion: bool, ring_margin: f32) {
        use bounds::Guard;
        let mut guard = self.draw_bounds.lock().unwrap();
        let b = &mut *guard;
        b.frame += 1;
        let frame = b.frame;
        // what the frames now read back counted.
        let (opaque, blend, shadow, probe, probe_faces, trees, hlod) = (&mut b.opaque, &mut b.blend, &mut b.shadow, &mut b.probe, &mut b.probe_faces, &mut b.trees, &mut b.hlod);
        let secondary = &mut b.secondary;
        let capture = b.capture;
        b.feedback.collect(
            |(m, _, _)| m.frame,
            |(m, serial, submitted_probe), w| {
                let word = |at: u64, k: usize| w.get((capture.offset(at) / 4) as usize + k).copied().unwrap_or(0);
                secondary.record_submitted(m, serial, submitted_probe, word);
                let late = if m.occlusion { word(FB_CITY, 10) } else { 0 };
                opaque.sample(m.frame, m.view, Guard { count: word(FB_CITY, 0).max(late), wide: word(FB_CITY, 16), ring: word(FB_CITY, 18) }, m.city[0].min(if m.occlusion { m.city[1] } else { u32::MAX }));
                blend.sample(m.frame, m.view, Guard { count: word(FB_CITY, 1), wide: word(FB_CITY, 17), ring: word(FB_CITY, 19) }, m.city[2]);
                if let Some((key, mask, drawn)) = m.shadow {
                    for c in 0..3 {
                        if mask & (1 << c) != 0 {
                            shadow[c].sample(m.frame, key, Guard { count: word(FB_SHADOW, c), wide: word(FB_SHADOW, 11 + c), ring: word(FB_SHADOW, 8 + c) }, drawn[c]);
                        }
                    }
                }
                if let Some((pos, _, drawn)) = m.probe {
                    probe.sample(m.frame, pos, Guard { count: word(FB_PROBE, 0), wide: 0, ring: word(FB_PROBE, 2) }, drawn);
                    if word(FB_PROBE, 0) > drawn {
                        *probe_faces = None; // count again
                    }
                }
                if let Some(pos) = m.probe_count {
                    *probe_faces = Some((pos, [0, 1, 2, 3, 4, 5].map(|f| word(FB_PROBE, 4 + f))));
                }
                if let Some(drawn) = m.trees {
                    trees.sample(m.frame, m.view, Guard { count: word(FB_TREES, 0), wide: word(FB_TREES, 4), ring: word(FB_TREES, 5) }, drawn);
                }
                if let Some(drawn) = m.hlod {
                    hlod.sample(m.frame, m.view, Guard { count: word(FB_HLOD, 0), wide: word(FB_HLOD, 4), ring: word(FB_HLOD, 5) }, drawn);
                }
            },
        );
        // this frame's bounds: a guard the newest sample's view covers, else the capacity.
        let cam = cameras.source;
        let view = bounds::ViewKey::from_frame(cameras, ring_margin);
        let o = b.opaque.bound(frame, 8, |k| k.cover(&view));
        let g = b.blend.bound(frame, 8, |k| k.cover(&view));
        let (mask, eye, to_sun) = self.look.shadow_refresh();
        let shadow = (mask != 0).then(|| {
            let key = ShadowKey { eye, to_sun, lens: [cam.fov_y_deg, cam.aspect, cam.near, cam.far], view, margin: self.look.guard_move() };
            let mut drawn = [0u32; 3];
            for (c, d) in drawn.iter_mut().enumerate() {
                if mask & (1 << c) != 0 {
                    *d = b.shadow[c].bound(frame, 16, |k| k.cover(&key));
                }
            }
            (key, mask, drawn)
        });
        self.look.set_shadow_bounds(Some(shadow.map_or([0; 3], |s| s.2)));
        // the probe's faces wait for their capture's count pass (one frame of
        // compute, read back a few frames later), then draw with those counts.
        // (A probe list left in the count emulation, the probe grid's, is not planned here.)
        let mut probe_count = None;
        let probe = match self.probe.job().filter(|_| !self.probe.in_count_emulation()) {
            Some((face, pos)) => match b.probe_faces {
                Some((p, counts)) if p == pos => {
                    let n = if bounds::at_capacity_forced() { self.object_count } else { bounds::pad(counts[face as usize % 6], 8).min(self.object_count) };
                    b.probe.stats.frames += 1;
                    b.probe.stats.drawn += n as u64;
                    b.probe.stats.max_bound = b.probe.stats.max_bound.max(n);
                    Some((pos, face, n))
                }
                _ => {
                    self.probe.defer_this_frame();
                    if b.probe_asked.is_none_or(|(p, f)| p != pos || frame.saturating_sub(f) > 30) {
                        b.probe_asked = Some((pos, frame));
                        self.probe.write_count(queue, pos);
                        probe_count = Some(pos);
                    }
                    None
                }
            },
            None => None,
        };
        let trees = self.hlod_trees.get().map(|t| t.block_count()).filter(|&n| n > 0).map(|n| {
            b.trees.capacity = n;
            b.trees.bound(frame, 8, |k| k.cover(&view))
        });
        // the far layer: never more than its resident entries.
        let hlod = self.hlod.get().map(|h| {
            b.hlod.capacity = h.resident_bound();
            b.hlod.bound(frame, 8, |k| k.cover(&view))
        });
        b.now = Some(FrameBounds { frame, view, city: [o, o, g], occlusion, shadow, probe, probe_count, trees, hlod });
        b.feedback.stamp(queue, frame);
    }

    /// This frame's bounds (None: the lists are drawn with the indirect count,
    /// the count emulation's read-back bounds or one slot per object; before
    /// the first plan, nothing: every bound 0).
    pub fn frame_bounds(&self) -> Option<FrameBounds> {
        if !self.bounded || self.planet.is_some() {
            return None;
        }
        Some(self.draw_bounds.lock().unwrap().now.unwrap_or_default())
    }

    /// Read a saved clip's sun and probe cuts without another GPU transfer.
    pub fn secondary_clip_views(&self, after: u64) -> Option<serde_json::Value> {
        if !self.bounded || self.planet.is_some() || self.cluster_draw.is_none() {
            return None;
        }
        let b = self.draw_bounds.lock().unwrap();
        Some(b.secondary.report(b.now?.frame, after))
    }

    /// The bounded lists' running numbers by list (None without them): bench reports.
    pub fn bound_stats(&self) -> Option<Vec<(&'static str, bounds::BoundStats)>> {
        if !self.bounded {
            return None;
        }
        let b = self.draw_bounds.lock().unwrap();
        Some(vec![
            ("city_opaque", b.opaque.stats),
            ("city_glass", b.blend.stats),
            ("shadow_near", b.shadow[0].stats),
            ("shadow_middle", b.shadow[1].stats),
            ("shadow_far", b.shadow[2].stats),
            ("probe", b.probe.stats),
            ("far_trees", b.trees.stats),
            ("far_layer", b.hlod.stats),
        ])
    }

    /// Forget the bounded lists' samples (the next frames draw at capacity until new ones arrive).
    pub fn reset_bounds(&self) {
        self.draw_bounds.lock().unwrap().reset();
    }

    /// (the bounded draws) this frame's city lists emptied to their bounds
    /// before the cull appends (a list not planned draws nothing, never the count).
    fn encode_bounded_clears(&self, enc: &mut wgpu::CommandEncoder) {
        let Some(m) = self.frame_bounds() else { return };
        let n = self.object_count as u64 * DRAW_ARGS_BYTES;
        clear_list(enc, &self.draw_buf, 0, m.city[0], DRAW_ARGS_BYTES);
        clear_list(enc, &self.draw_buf, n, m.city[2], DRAW_ARGS_BYTES);
        if m.occlusion {
            clear_list(enc, &self.draw_buf, 2 * n, m.city[1], DRAW_ARGS_BYTES);
        }
    }

    fn cull_city_objects(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.cull_bg, &[]);
        if self.group_count > 0 {
            pass.set_pipeline(&self.lod_pipeline);
            pass.dispatch_workgroups(self.group_count.div_ceil(64), 1, 1);
        }
        pass.set_pipeline(&self.cull_pipeline);
        pass.dispatch_workgroups(self.object_count.div_ceil(64), 1, 1);
    }

    // True only when this camera just encoded the regional opaque selector.
    fn encode_cull(&self, enc: &mut wgpu::CommandEncoder, occlusion: bool, ts: Option<(&wgpu::QuerySet, u32)>) -> bool {
        enc.clear_buffer(&self.counter_buf, 0, None);
        if let Some(planet) = &self.planet {
            // The city cull itself writes the cluster routes and demand bitmap.
            // Keep both intact until the next city selection, including when
            // the last city's diagnostic copy could not get a staging slot.
            let encoded = planet.encode_clusters(enc, ts);
            if !encoded {
                lighting::empty_span(enc, ts, 0, "lod+cull (regional view)");
            }
            return encoded;
        }
        if let Some(c) = &self.cluster_draw { c.clear(enc); }
        if let Some(m) = &self.model_lods { m.clear_view(enc); }
        let ug = self.look.sky.underground_frame();
        // (the bounded draws: the far layer's and the distant trees' bounds; a list not planned draws nothing)
        let fb = self.frame_bounds();
        let hlod = self.hlod.get().filter(|_| !ug.no_sky_portal); // hlod
        if let Some(h) = hlod {
            h.clear(enc, fb.map(|m| m.hlod.unwrap_or(0)));
        }
        let hlod_trees = self.hlod_trees.get().filter(|_| !ug.no_sky_portal);
        if let Some(t) = hlod_trees {
            t.clear(enc, fb.map(|m| m.trees.unwrap_or(0))); // stage 4
        }
        let tw = ts.map(|(q, base)| wgpu::ComputePassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("lod+cull"), timestamp_writes: tw });
        self.cull_city_objects(&mut pass);
        if let Some(c) = &self.cluster_draw { c.encode(&mut pass); }
        // without occlusion the far layer is culled here (after the LOD
        // pass wrote the state); with it, after the pyramid (encode_with_ids).
        if let Some(h) = hlod {
            if !occlusion {
                h.encode_cull(&mut pass, None);
            }
        }
        if let Some(t) = hlod_trees {
            if !occlusion {
                t.encode_cull(&mut pass, None); // stage 4, the tree blocks
            }
        }
        false
    }

    /// Finish armed frames' parts on worker threads (split_finish.rs; once, the
    /// pool stays). Off (the default; `--split-finish` turns it on): every frame one command buffer.
    pub fn attach_split_finish(&self, device: &wgpu::Device) {
        let _ = self.split_finish.get_or_init(|| std::sync::Arc::new(split_finish::FinishPool::new(device, split_finish::WORKERS)));
    }

    /// Cut the next `encode` into parts the pool's workers finish (nothing
    /// without a pool). The frame's encoder then goes to `finish_frame`.
    pub fn arm_split_finish(&self) {
        if let Some(p) = self.split_finish.get() {
            p.set_cuts(lab::toggle_u32("split_cuts", split_finish::CUTS));
            p.set_hold(settled_uniforms::on());
            p.arm();
        }
        frame_order::arm(self.gpu_device(), self.split_finish.get().filter(|p| p.armed()).cloned());
    }

    /// The frame's command buffers in their order: the armed frame's parts,
    /// then `enc` (what the caller recorded after `encode` goes in it) finished.
    pub fn finish_frame(&self, enc: wgpu::CommandEncoder) -> Vec<wgpu::CommandBuffer> {
        match self.split_finish.get() {
            Some(p) if p.armed() => {
                frame_order::disarm();
                p.take(enc)
            }
            _ => frame_order::take(enc),
        }
    }

    /// (split finish) at a pass boundary of an armed frame: what `enc` holds to a worker.
    fn cut_frame(&self, enc: &mut wgpu::CommandEncoder, place: u32) {
        if let Some(p) = self.split_finish.get().filter(|p| p.cuts_at(place)) {
            p.cut(enc);
        }
    }

    /// Record one frame: LOD + cull pass, then one render pass with one
    /// indirect multi-draw per pipeline (opaque, then transparent).
    /// `resolve` is the MSAA resolve target when sample_count > 1; `ids` the
    /// Rg32Uint target when the renderer was made with `debug_ids`.
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.encode_with_ids(enc, color, resolve, depth, None, ts)
    }

    pub fn encode_with_ids(
        &self,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        ids: Option<&wgpu::TextureView>,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.encode_with_previews(enc, color, resolve, depth, ids, ts, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_previews(
        &self,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        ids: Option<&wgpu::TextureView>,
        ts: Option<(&wgpu::QuerySet, u32)>,
        previews: &[reload::Output],
    ) {
        self.encode_camera(enc, color, resolve, depth, ids, ts, previews, None, false);
    }

    /// Only the presenting owner knows its frame counter and live scene revision.
    /// Shots, benchmarks and other offscreen callers leave the source unstamped.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_camera(
        &self,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        ids: Option<&wgpu::TextureView>,
        ts: Option<(&wgpu::QuerySet, u32)>,
        previews: &[reload::Output],
        origin: Option<cluster_draw::PresentedFrame>,
        sample_live_grass: bool,
    ) {
        crate::pipeline_threads::apply_command_buffer_toggle();
        if let Some(agents) = self.agents.get() { agents.begin_player_trace(); }
        if let Some(split) = &self.vt_split {
            split.begin_frame();
        }
        // Isolated draws need neither the city's cull nor its render
        // targets. Issue before city work to reduce GPU pipeline overlap.
        for preview in previews {
            preview.measure_models(self, enc);
        }
        let (ug, far_lamps_live) = self.look.sky.city_visibility();
        let far_lights = self.hlod_lights.get().filter(|_| far_lamps_live);
        let city_view = self.planet.is_none();
        if city_view && let Some(c) = &self.counts {
            if self.last_view.lock().unwrap().is_some_and(|(_, seen_w, seen_a)| seen_w != self.vis_writes() + self.occlusion.resets() || seen_a != self.vis_added()) {
                c.relax(); // written since the update: no motion-aware bound this frame
            }
            c.encode_zero(enc);
        }
        self.encode_bounded_clears(enc); // (the bounded draws) the city's lists to their bounds
        let fb = self.frame_bounds();
        let regional_clusters = self.encode_cull(
            enc, self.compact && self.occlusion_frame.load(std::sync::atomic::Ordering::Relaxed), ts,
        );
        // the lighting additions' own timestamps (their hooks write their slots
        // every frame while a set is given; without one, an idle hook records nothing).
        let lighting_ts = self.lighting_ts.frame();
        let lts = lighting_ts.as_ref().map(|(q, b, _)| (q, *b));
        let probe_ts = lighting_ts.as_ref().and_then(|(q, b, probes)|
            probes.then_some((q, *b + lighting::QUERIES_PER_FRAME)));
        // sun shadow cull + depth passes; the city renders into the HDR
        // target (resolving MSAA into it) and post writes the output.
        // the ground cover's casters go into each refreshed cascade's pass (nothing attached: none).
        if self.planet.is_none() && !ug.no_sky_portal && rigid_vegetation::foliage_enabled() && lab::toggle_u32("rest_meas", 0) & 4 == 0 {
            self.groundcover.encode_grass_pre(enc);
        }
        // TEMP (rest track, measurement only): `rest_meas` bits leave parts of the frame out.
        let rest_meas = lab::toggle_u32("rest_meas", 0);
        let agents = self.agents.get().filter(|_| self.planet.is_none() && rest_meas & 1 == 0);
        let groom_start = self.rt_gi.as_ref().and_then(|g| g.start_groom(agents));
        let props = self.props.get().filter(|_| self.planet.is_none() && rest_meas & 2 == 0);
        // (`--merge-caster-passes`) their culls first, their casters at the end
        // of each cascade's own pass.
        let merged = shadow_merge::wanted();
        if merged {
            if let Some(a) = agents {
                a.encode_with(enc, &self.look, false);
            }
            if let Some(p) = props {
                p.encode_pre_with(enc, &self.look, false);
            }
        }
        self.bound_shadow_lists(); // at encode time: every write so far is in the CPU copy
        self.look.encode_shadows_with(enc, &self.vertex_buf, &self.index_buf, ts, &|pass, c| {
            if !ug.no_sky_portal {
                self.groundcover.draw_shadow(pass, c, &self.look);
            }
            if merged {
                if let Some(a) = agents {
                    a.draw_shadow_view(pass, c, c, &self.look);
                }
                if let Some(p) = props {
                    p.draw_shadow_view(pass, c, c, &self.look);
                }
            }
        });
        if ug.no_sky_portal || self.planet.is_some() {
            lighting::empty_span(enc, lts, lighting::Q_FAR_SHADOW, "far shadow (underground)");
        } else {
            self.far_shadow.encode(enc, self, lts); // the far sun shadow map (lighting)
        }
        if city_view {
            self.ambient.encode_frame(enc, &self.look, lts, origin.map(|frame| (&self.queue, frame)));
        } else {
            lighting::empty_span(enc, lts, lighting::Q_AMBIENT_UPLOAD, "city ambient (regional view)");
        }
        if let Some(a) = agents.filter(|_| !merged) {
            a.encode(enc, &self.look); // cull + LOD compute, casters into the refreshed cascades
        }
        if let Some(p) = self.props.get() {
            if props.is_none() {
                p.discard_brick_selection(enc);
            } else if !merged {
                p.encode_pre(enc, &self.look); // cascade cull + casters (and the camera cull with occlusion off)
            }
        }
        // All near caster lists and live poses are ready. Use the rock list
        // before the next ground-cover cull replaces it.
        let page_receivers = self.planet.is_none() && self.look.virtual_maps.is_some()
            && !ug.no_sky_portal && !self.debug_ids && rest_meas & 7 == 0
            && depth.texture().sample_count() == 1
            && depth.texture().usage().contains(wgpu::TextureUsages::TEXTURE_BINDING);
        self.cut_frame(enc, split_finish::at::CASCADES);
        self.encode_virtual_depth(enc, page_receivers, lts);
        self.cut_frame(enc, split_finish::at::PAGES);
        if self.planet.is_none() && !ug.no_sky_portal {
            if rest_meas & 4 == 0 { self.groundcover.encode_pre(enc, &self.look); }
            if let Some(hr) = &self.hybrid_rooms {
                hr.encode_pre(enc, self.compact && self.occlusion_frame.load(std::sync::atomic::Ordering::Relaxed));
            }
        }
        // the scene probe's face for this frame (after the shadows it is lit with).
        let submitted_probe = if self.planet.is_none() {
            let pbg = self.probe_draw_bg.lock().unwrap()[self.probe.front().0].clone();
            // a finished capture flips the front cube; the city pass below
            // takes that cube's bind group (made in advance), nothing is rebuilt.
            if fb.is_some_and(|m| m.probe_count.is_some()) {
                self.probe.encode_count(enc); // the capture's per-face counts (bounds.rs)
            } else {
                self.probe.encode_face_count(enc); // (the count emulation, probe::ProbeFaceCounts) the same, when asked
            }
            // (the bounded draws: the face's planned bound, unless the list stays in the count emulation)
            let probe_bound = fb.filter(|_| !self.probe.in_count_emulation()).map(|m| m.probe.map(|p| p.2).unwrap_or(0));
            let (_, single) = self.probe.encode_submitted(enc, &self.vertex_buf, &self.index_buf, &pbg, &self.look, ts.map(|(q, b)| (q, b + Q_PROBE)), probe_bound);
            let grid = self.probe_grid.encode(enc, self, lts);
            // Both routes share one counter buffer. Never attribute an ambiguous copy.
            single.xor(grid)
        } else {
            lighting::empty_span(enc, ts, Q_PROBE, "city probe (regional view)");
            lighting::empty_span(enc, lts, lighting::Q_PROBE_GRID, "city probe grid (regional view)");
            None
        };
        // (`--npc-hero`) the hero probe's faces.
        if self.planet.is_none() && let (Some(hp), Some(hp_bgs)) = (&self.hero_probe, &self.hero_probe_draw_bgs) {
            let bgs = hp_bgs.lock().unwrap()[self.probe.front().0].clone();
            hp.encode(enc, &self.vertex_buf, &self.index_buf, &bgs, &self.look);
        }
        // the frame's lights (lamps, headlamps) gathered and clustered before the city reads them.
        if self.planet.is_none() {
            self.look.encode_sky_lights(enc, self.agents.get(), self.props.get(), ts);
            self.light_shadow.encode(enc, self, lts);
        } else {
            // The sky pass also builds the current view's cloud shadows.
            self.look.encode_sky_lights(enc, None, None, ts);
            lighting::empty_span(enc, lts, lighting::Q_LIGHT_SHADOWS, "city lamps (regional view)");
            lighting::empty_span(enc, lts, lighting::Q_HEADLIGHT_SHADOWS, "city headlights (regional view)");
        }
        // unified 2D liquid SWE physics + phase memory + micro-ripple compute substeps, before the city & water read them.
        self.liquid.encode_compute(enc, ts.map(|(q, b)| (q, b + Q_LIQUID_SIM)));
        self.cut_frame(enc, split_finish::at::LIGHTS); // (split finish) the culls, shadows, probes and lights finish on a worker
        let output = resolve.unwrap_or(color);
        let out_size = (output.texture().width(), output.texture().height());
        let allow_scale = !self.debug_ids
            && resolve.is_none()
            && depth.texture().sample_count() == 1
            && depth.texture().usage().contains(wgpu::TextureUsages::TEXTURE_BINDING);
        let (hdr, scaled_depth) = self.look.hdr_target_scaled(out_size.0, out_size.1, allow_scale);
        let active_depth = scaled_depth.as_ref().unwrap_or(depth);
        let render_size = (hdr.texture().width(), hdr.texture().height());
        let drs_active_size = if allow_scale && self.look.drs_active() {
            let active = self.drs.lock().unwrap().active_dims(out_size);
            let clamped = (active.0.min(render_size.0).max(1), active.1.min(render_size.1).max(1));
            self.look.sky.set_active_render_size(clamped);
            self.look.set_drs_active_size(clamped, (0, 0));
            Some(clamped)
        } else {
            None
        };
        let active_size = drs_active_size.unwrap_or(render_size);
        let drs_subrect = active_size != render_size;
        let (color, resolve) = if resolve.is_some() { (color, Some(&hdr)) } else { (&hdr, None) };
        // the occlusion pass reads the depth after the city pass.
        // only a single-sample depth (the pyramid also reads MSAA depth, so usage alone no longer says it).
        let keep_depth = page_receivers || scaled_depth.is_some()
            || ((self.look.options.ao || self.look.sky_wants_depth())
                && active_depth.texture().usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && active_depth.texture().sample_count() == 1); // + the sky passes
        // the wire pass after the late city pass depth-tests against it.
        let keep_depth = keep_depth || self.props.get().is_some_and(|p| p.wires_pending());
        // (`--rt-gi`, `--rt-reflect`, `--glass-rt`) update the traced scene round this frame's
        // camera before the city pass so frames outside RT reach (e.g. high overview where
        // `eye.y > 420 m` or `scene.live()` is false) skip the 4-MRT G-buffer and `CityPart::Rest`
        // split altogether.
        let view_scene = self.view_rt_scene();
        let rt_eligible = self.trace_camera_supported()
            && view_scene.is_some()
            && self.rt_composite.is_some()
            && resolve.is_none()
            && active_depth.texture().usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            && active_depth.texture().sample_count() == 1;
        self.invalidate_lumen_on_cut(rt_eligible);
        let mut skin_timed = false;
        if rt_eligible {
            if self.planet.is_some() {
                if let (Some(scene), Some((_, eye, _, _))) = (view_scene, self.look.current_camera()) {
                    scene.update(enc, eye);
                }
            } else if let Some(scene) = &self.rt_scene {
                scene.sync_interior_scale(&self.look); // (`--interior-pbr`) the practicals at the hour (nothing without them)
                // DI reads the bound frame light count directly. This flag only
                // gates local bounce on secondary rays.
                scene.set_local_lights_enabled(self.look.options.rt_local_lights);
                scene.sync_lamp_faces(self.look.sky.lamp_face_gain());
                if let Some(w) = self.water.get() {
                    let wind_rough = w.plan().map(|p| (p.state.bay.u10 as f32 / 14.0).clamp(0.12, 1.0)).unwrap_or(0.35);
                    if scene.sync_water(self.water_active(), w.sea_level_y(), self.water_clock() as f32, wind_rough) {
                        if let Some(rc) = &self.radiance_cache {
                            rc.reset();
                        }
                    }
                }
                if let Some((_, eye, _, _)) = self.look.current_camera() {
                    if let Some(a) = self.agents.get() {
                        scene.sync_agents_from(a, eye);
                        // (`--rt-scene-match`) the nearest people and animals posed as drawn; else as before.
                        scene.skin_people(enc, a, eye, lts);
                        skin_timed = true;
                    }
                    scene.sync_dynamic_lights(enc, self.agents.get(), eye, &self.look);
                    scene.update_with_props(enc, eye, self.props.get(), origin);
                }
            }
        }
        if !skin_timed {
            lighting::empty_span(enc, lts, lighting::Q_RT_SKIN, "rt-skin (off)");
        }
        let rt = match (view_scene, &self.rt_composite) {
            (Some(s), Some(c)) if rt_eligible && s.live() => {
                Some((s, c, c.gbuffer_views(render_size)))
            }
            _ => None,
        };
        // (`--vt-visible-feedback`) one page request a pixel, beside the G-buffer
        let page_requests = self.vt_visible.as_ref().filter(|_| rt.is_some()).map(|v| (v, v.view(render_size)));
        if let Some(planet) = &self.planet {
            // The same live scene, primary depth and MRT admission as GroundV.
            planet.encode_blades(self, enc, rt.is_some());
        }
        // A view can satisfy the attachment checks but lose its final
        // resident instance during update. Do not bridge that visibility gap.
        if rt_eligible && rt.is_none() {
            self.invalidate_lumen_region();
        }
        // (`EO_LIVE_GAME=1`) the installed real-frame reload, read once for the whole frame.
        cache_log::frame();
        let live_game = self.live_game.as_ref().and_then(live_game::LiveGame::current);
        let live_city = live_game.as_ref().and_then(|g| g.city.as_ref());
        let opaque_city: &wgpu::RenderPipeline = match (&rt, &self.opaque_rt_pipeline, &self.class_rt_pipelines) {
            (Some(_), Some(p), _) => p,
            (Some(_), None, Some(cp)) => &cp.general,
            _ => self.opaque_pipeline.as_ref().unwrap_or_else(|| &self.class_pipelines.as_ref().expect("opaque or class pipelines").general),
        };
        // (`--glass-rt`) bind `blend_rt_pipeline` ONLY when `rt.is_some()` (i.e. `eye.y <= 420 m`,
        // `scene.update()` ran for this view, and `scene.live()` is true); fall back to `blend_pipeline`
        // otherwise so high-altitude or frame-0 glass never traces an unbuilt or stale TLAS.
        let use_blend_rt = self.planet.is_none() && rt.is_some() && self.blend_rt_pipeline.is_some();
        // (`--glass-reproject`) the panes' mirror-image distances at the scene's size, cleared to
        // 0 (no pane) before the transparent glass writes them
        let glass_hit = match (&self.glass_hit_bgl, use_blend_rt) {
            (Some((bgl, front)), true) => Some(self.glass_hit_target(bgl, *front, render_size, active_depth, enc)),
            (Some(_), false) => {
                // Retire pane depths, layers and history even outside a diagnostic view.
                *self.glass_hit.lock().unwrap() = None;
                None
            }
            _ => None,
        };
        // (`--car-rt`) the traced scene's group for the cars' traced pipelines, when it was built for this view.
        let car_rt_bg = rt.as_ref().filter(|_| self.planet.is_none()).map(|(s, _, _)| {
            if let Some(a) = self.agents.get() {
                a.encode_car_rt_maps(enc, s.bind_group()); // probe compute reads the merged RT roster
            }
            // Only direct trace fragments bind group 3. Mapped draws only test scene availability.
            s.car_fragment_bind_group()
        });
        // (`--glass-early-tests`; the lab toggle picks the other form)
        let active_blend = &self.glass_pairs.pick(if use_blend_rt { self.blend_rt_pipeline.as_ref().unwrap() } else { &self.blend_pipeline });
        // the bridges' wire members over the resolved frame (single-sample depth only), not in the glass pass.
        let wire_overlay = city_view && !ug.no_sky_portal && !self.debug_ids && depth.texture().sample_count() == 1 && self.landmarks.get().is_some_and(|l| l.overlay());
        // (`--taa-polish`) draw unjittered tent-CDF street + bridge wires onto non-history `post_hdr`
        // AFTER `sky-resolve` and BEFORE DoF / Motion Blur / `sky-bloom` (never touching `t.hist[parity]`).
        // The overlay projects a steady wire but tests it against jittered depth.
        // Through an opening even a stationary frame can alternate between
        // foreground and sky. Draw street wires with their occluders so the
        // temporal resolve sees one coverage sample for both.
        let post_resolve_wires = city_view && allow_scale && self.look.taa_polish_active()
            && self.look.sky.options().any_post()
            && !(temporal_stability::motion_coverage() && room_air::on()
                && self.look.in_interior_volume(*self.last_eye.lock().unwrap()));
        let resolved_scalp = self.agents.get().filter(|_| city_view).and_then(|a| a.resolved_scalp());
        let keep_depth = keep_depth || wire_overlay || post_resolve_wires || resolved_scalp.is_some();
        // photo mode's depth of field reads it after the sky passes.
        let keep_depth = keep_depth || (self.photo_mode.active() && active_depth.texture().usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && active_depth.texture().sample_count() == 1);
        // (`--car-contact`) the cars' occlusion of the street reads it after the city pass.
        let keep_depth = keep_depth || city_view && self.agents.get().is_some_and(|a| a.contact_reads(active_depth));
        // (`--npc-hero`) the heroes' subsurface pass reads it after the city pass.
        let keep_depth = keep_depth || city_view && self.agents.get().is_some_and(|a| a.hero_reads_depth(active_depth));
        // (`--scale-card`) a bench reads the scene depth back after the frame.
        let rest_skip = if rt.is_some() { lab::toggle_u32("rest_skip", 0) } else { 0 };
        let post_rest_probe = city_probe::shot_depth_requested(self);
        let grass_requested = city_probe::grass_requested(self)
            || (origin.is_some() && sample_live_grass && city_probe::coverage_enabled());
        let grass_sample = (grass_requested && city_view
            && !ug.no_sky_portal && !self.debug_ids && rest_skip == 0 && rest_meas == 0
            && lab::toggle_u32("city_skip", 0) == 0
            && rigid_vegetation::foliage_enabled() && self.groundcover.has_grass_feedback())
            .then(|| groundcover::GrassSample::new(&self.look.device));
        let instance_votes = city_probe::instance_votes::begin(self, enc);
        let keep_depth = keep_depth || post_rest_probe || self.keep_depth_readback.load(std::sync::atomic::Ordering::Relaxed);
        let draw_bg = self.draw_bg.lock().unwrap()[self.probe.front().0].clone(); // the front cube's
        let blend_rt_draw_bg = self.blend_rt_draw_bg.as_ref().map(|m| m.lock().unwrap()[self.probe.front().0].clone());
        // Take all city bounds under one lock after any second-encode
        // relaxation. Only the volume lists can take a smaller geometry cap.
        let city_bounds = self.main_lists.as_ref().map(|lists| {
            let mut bounds = lists.bounds::<{ city_draws::FIRST_NEAR + 4 }>();
            if let Some(limits) = &self.street_limits
                && let Some(caps) = self.look.with_active_interiors(|rooms, mask| limits.lock().unwrap().caps(rooms, mask))
            {
                for (n, cap) in bounds[city_draws::FIRST_NEAR..].iter_mut().zip(caps) {
                    *n = (*n).min(cap);
                }
            }
            bounds
        });
        let frame_ranges = self.frame_ranges.lock().unwrap().clone(); // (fixed-slot lists) this frame's ranges
        // with occlusion on the city is two passes, the early
        // (objects visible last frame, depth kept for the pyramid) and the
        // late (newly visible objects, agents, the sky, the glass); off, one pass.
        let occlusion = self.planet.is_none() && self.compact && self.occlusion_frame.load(std::sync::atomic::Ordering::Relaxed);
        // with the water pass on, the glass is drawn after the water (its own pass below).
        // Only this frame's native cache can publish sea irradiance.
        if let Some(w) = self.water.get() { w.invalidate_water_gi(); }
        let water = self.water.get().filter(|_| self.planet.is_none() && self.water_active() && !ug.below_street);
        let water_on = water.is_some();
        // When single-sample with no debug_ids or visible surf strip (and not deferred to post-resolve
        // under `--taa-polish`), fold the overhead wires into the water pass (or `CityPart::Rest` /
        // late city pass when water is off, never into the 4-MRT opaque RT pass since `last == false`
        // there) to avoid a separate full-screen HDR + depth TBDR render pass.
        let fold_wires = !post_resolve_wires && !self.debug_ids && resolve.is_none() && (!water_on || !self.surf.get().is_some_and(|s| s.has_visible()));
        // What a city pass draws: everything (without the traced light), the
        // opaque city alone (with its G-buffer), or the rest after the composite.
        #[derive(Clone, Copy, PartialEq)]
        enum CityPart {
            All,
            Opaque,
            Rest,
        }
        // (`tsw`: the timestamp set and the slot of the pass's begin; its end is the next.)
        // Only the main camera may hand an encoded receiver range to Rest.
        // Keep the decision local to this frame, even with a lab replay.
        let people_drawn = std::cell::Cell::new(false);
        let prop_receivers = std::cell::Cell::new(false);
        let car_receivers = std::cell::Cell::new(0);
        if let Some(a) = self.agents.get() { a.begin_people_view(); }
        let counting = self.vt_counting.as_ref().filter(|_| lab::toggle_u32("vt_visible", 1) == 0);
        // (`--drop-replaced-light`) whether this frame's near triangles may leave the replaced light out
        // (`--lamp-kinds`) the city's bins and the plain glass take their second shaders
        let tube_lamps = lamp_kinds::wanted() && self.look.sky.tube_lamps();
        if let Some(b) = &self.city_bins { b.set_near(&self.queue, self.old_light_near(rt.is_some())); }
        // (`--city-bins`) the city by faces and materials; anything unusual keeps the lists' own shaders.
        let bins = (|| {
            let b = self.city_bins.as_ref().ok_or_else(|| {
                if !city_bins::on() { "disabled" }
                else if self.class_rt_pipelines.is_none() { "no traced material classes" }
                else if virtual_texture::enabled() && self.vt_visible.is_none() { "no visible virtual texture feedback" }
                else { "unsupported renderer configuration" }
            })?;
            let bounds = city_bounds.as_ref().ok_or("no counted city lists")?;
            if rt.is_none() { return Err("no live traced G-buffer"); }
            if !occlusion { return Err("occlusion disabled"); }
            if fb.is_some() { return Err("bounded draws"); }
            if !previews.is_empty() || live_city.is_some() { return Err("preview or live city"); }
            if counting.is_some() || self.city_probe.is_some() || self.debug_ids { return Err("diagnostic override"); }
            if drs_active_size.is_some() || scaled_depth.is_some() { return Err("scaled viewport"); }
            if self.cluster_draw.as_ref().is_some_and(|c| !c.in_arena() || c.material_layout().is_none()) {
                return Err("incompatible camera material layout");
            }
            if lab::toggle_u32("city_skip", 0) != 0 || !lab::toggle_bool("city_bins", true) {
                return Err("lab override");
            }
            let frame = b.begin(&self.queue, self.class_rt_pipelines.as_ref(), render_size, tube_lamps)
                .ok_or("material pipelines unavailable")?;
            Ok((b, bounds, frame))
        })();
        let bin_draw = match &bins {
            Ok((b, _, _)) => b.camera_draw(),
            Err(reason) => city_bins::CameraDraw::Bypassed(*reason),
        };
        let bins = bins.ok();
        // (`--drop-replaced-light`) and then the composite says what it kept
        if let Some((_, c, _)) = &rt { c.set_kept(bins.as_ref().filter(|(_, _, f)| f.near).map(|_| render_size)); }
        // (`--city-clusters`) the kit's walls by cluster in the faces pass
        let clustered = bins.as_ref().zip(self.city_clusters()).zip(Some(lab::toggle_u32("city_clusters", 1)).filter(|&step| step > 0)).and_then(|(((b, bounds, _), c), step)| {
            let lists = |late| b.lists(late).map(|(_, region, word)| city_clusters::List {
                base: region as u32 * self.object_count,
                word: word as u32,
                bound: bounds[city_list(4 * word)].min(self.object_count),
            }).collect::<Vec<_>>();
            let early = lists(false);
            Some((c, c.begin(&self.queue, &early, &lists(true), render_size, step)?, early.len()))
        });
        // (`--glass-by-material`) the traced glass by its panes' shaders; the cull's list while the
        // plain one is built, and where its pipeline is another.
        let glass_runs = self.glass_runs.as_ref().filter(|_| {
            use_blend_rt && occlusion && fb.is_none() && self.city_probe.is_none() && rest_meas & 8 == 0
                && early_tests::glass() == early_tests::glass_switch() && lab::toggle_bool("glass_by_material", true)
        }).and_then(|g| {
            let planes = (*self.last_frustum.lock().unwrap())?;
            let eye = *self.last_eye.lock().unwrap();
            // (`--sealed-rooms`) the volumes the frame's shaders read, none on the planet's frames
            let rooms = if sealed_rooms::wanted() && self.planet.is_none() { self.look.sealing_rooms() } else { Default::default() };
            Some((g, g.begin(&self.queue, self.blend_rt_pipeline.as_ref(), &planes, eye, tube_lamps, rooms, self.planet.is_none() && self.cluster_draw.is_some())?))
        });
        let backdrop = self.look.glass_backdrop(active_size, hdr.texture().format(), |target| {
            self.water.get()?.retain_scene(hdr.texture(), target, water_on && drs_active_size.is_none())
        });
        let capture_backdrop = |enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView| {
            let dest = target.texture();
            enc.copy_texture_to_texture(hdr.texture().as_image_copy(), dest.as_image_copy(), dest.size());
        };
        let city_pass = |enc: &mut wgpu::CommandEncoder, late: bool, last: bool, part: CityPart, tsw: Option<(&wgpu::QuerySet, u32)>, replay: Option<(&reload::Targets, &reload::Version)>, control: Option<&ClassPipelines>| {
            // Reuse the real early/late lists and camera for private raster previews.
            // No second cull, simulation tick, temporal write or shared target.
            let preview = replay.map(|(_, version)| version);
            // The ground draw lives in the last city pass (after RT when present).
            // Private replays and early instrumentation never own this sample.
            let grass = grass_sample.as_ref().filter(|_| last && part != CityPart::Opaque
                && replay.is_none() && control.is_none());
            let ownership = self.cluster_draw.as_ref().and_then(|c| c.material_bindings());
            let (color, active_depth, resolve) = match replay {
                Some((t, _)) => (&t.color, &t.depth, t.resolve.as_ref()),
                None => (color, active_depth, resolve),
            };
            let drs_subrect = drs_subrect && replay.is_none();
            let water_on = water_on && replay.is_none();
            let use_blend_rt = use_blend_rt && replay.is_none();
            let active_blend = if replay.is_some() { &self.blend_pipeline } else { active_blend };
            let opaque_city = if replay.is_some() { self.opaque_pipeline.as_ref().unwrap_or(opaque_city) } else { opaque_city };
            let car_rt_bg = car_rt_bg.filter(|_| replay.is_none());
            // Only the real full-size early G-buffer pass. The ownership layout
            // implies Nanite is drawing through the same city command arena.
            let full_early = || {
                part == CityPart::Opaque && !late && !last && occlusion && self.compact && self.sample_count == 1
                    && self.planet.is_none() && self.class_rt_pipelines.is_some() && !self.debug_ids
                    && drs_active_size.is_none() && scaled_depth.is_none()
                    && replay.is_none() && previews.is_empty() && live_city.is_none()
                    && !drs_subrect && city_bounds.is_some()
                    && (self.cluster_draw.is_none() || ownership.is_some())
            };
            let mut late_routes = (late && occlusion && part == CityPart::Opaque
                && control.is_none() && replay.is_none() && city_probe::late_routes_requested(self))
                .then(Vec::new);
            let mut pending = self.city_probe.as_ref().filter(|_| {
                full_early() && active_size == (1920, 1080) && lab::toggle_u32("city_skip", 0) == 0
            }).map(|p| p.lock().unwrap());
            let mut probe = pending.as_mut().and_then(|p| p.as_mut()).filter(|p| p.matches(tsw));
            let mut shaded = None;
            let mut tw = tsw.map(|(q, slot)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(slot), end_of_pass_write_index: Some(slot + 1) });
            if control.is_some() {
                let Some(p) = probe.as_deref_mut() else { return };
                if !p.start_control(self, enc) { return; }
                tw = (!p.isolated_original() || city_probe::writer_cost()).then(|| p.control_timestamps());
            } else if let Some(p) = probe.as_deref_mut() {
                p.arm_abba(self);
                p.begin_coverage(self, enc);
                shaded = p.shaded(self);
                if p.split() {
                    // The early class path always has general, street and landmark.
                    tw = p.timestamps(false);
                }
            }
            // (`--city-bins`) the early lists drew faces only, so the late pass draws the city's first colour.
            let binned = bins.as_ref().filter(|_| late && part == CityPart::Opaque && replay.is_none() && control.is_none());
            let load_colour = late && binned.is_none();
            let mut attachments = vec![Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: if last { resolve } else { None },
                ops: wgpu::Operations {
                    load: if load_colour { wgpu::LoadOp::Load } else if self.planet.is_some() { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Clear(wgpu::Color { r: 0.55, g: 0.66, b: 0.78, a: 1.0 }) },
                    store: wgpu::StoreOp::Store,
                },
            })];
            if self.debug_ids {
                let v = ids.expect("renderer made with debug_ids needs an ids target");
                attachments.push(Some(wgpu::RenderPassColorAttachment {
                    view: v,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if late { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color { r: u32::MAX as f64, g: u32::MAX as f64, b: 0.0, a: 0.0 }) },
                        store: wgpu::StoreOp::Store,
                    },
                }));
            }
            if let (CityPart::Opaque, Some((_, _, gb))) = (part, &rt) {
                // (`--rt-gi`) the G-buffer, cleared by the first opaque pass.
                for v in gb.iter().chain(page_requests.as_ref().map(|(_, view)| view)) {
                    attachments.push(Some(wgpu::RenderPassColorAttachment {
                        view: v,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: if load_colour { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) }, store: wgpu::StoreOp::Store },
                    }));
                }
            }
            if let Some(keys) = shaded {
                attachments.push(Some(keys.attachment()));
            }
            let n = self.object_count as u64;
            let blend_offset = n * DRAW_ARGS_BYTES;
            // (pipeline, list offset, count word): the early pass draws the
            // opaque list; the late pass the late opaque list, then the glass.
            // (`--rt-gi`) the opaque part draws the opaque lists with the G-buffer's
            // pipeline; the rest part what the late (or the one) pass draws after them.
            let base_lists: &[(&wgpu::RenderPipeline, u64, u64)] = match (part, occlusion, late) {
                (CityPart::All, false, _) => &[(opaque_city, 0, 0), (active_blend, blend_offset, 4)],
                (CityPart::All, true, false) => &[(opaque_city, 0, 0)],
                (CityPart::All, true, true) => &[(opaque_city, 2 * n * DRAW_ARGS_BYTES, 40), (active_blend, blend_offset, 4)],
                (CityPart::Opaque, true, true) => &[(opaque_city, 2 * n * DRAW_ARGS_BYTES, 40)],
                (CityPart::Opaque, _, _) => &[(opaque_city, 0, 0)],
                (CityPart::Rest, _, _) => &[(active_blend, blend_offset, 4)],
            };
            // Without the water pass, glass that samples opaque depth needs a
            // read-only continuation. Share the existing backdrop boundary,
            // draw every list just once and keep the original timing pair.
            let read_glass_depth = use_blend_rt && glass_hit.is_some();
            let split_glass = !water_on && self.planet.is_none() && replay.is_none()
                && (read_glass_depth || (backdrop.is_some() && control.is_none()))
                && base_lists.iter().any(|&(pipeline, _, _)| std::ptr::eq(pipeline, active_blend));
            let mut glass_end = split_glass.then_some(()).and_then(|_| {
                let (query_set, _) = tsw?;
                let writes = tw.as_mut()?;
                if !std::ptr::eq(writes.query_set, query_set) {
                    return None; // A diagnostic capture owns its own queries.
                }
                Some(wgpu::RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(writes.end_of_pass_write_index.take()?),
                })
            });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(match (part, late) {
                    (CityPart::Rest, _) => small_tiles::label("city-rest"),
                    (_, true) => small_tiles::label("city-late"),
                    _ => "city",
                }),
                color_attachments: &attachments,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: active_depth,
                    depth_ops: Some(wgpu::Operations {
                        load: if late { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(0.0) },
                        // (kept for the pyramid, the AO pass, or a debug-ids renderer's tests)
                        // Both the water pass and the glass continuation reload this depth.
                        store: if last && !keep_depth && !self.debug_ids && !water_on && !split_glass {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: tw,
                occlusion_query_set: grass.map(|g| &g.queries),
                multiview_mask: None,
            });
            if drs_subrect {
                pass.set_viewport(0.0, 0.0, active_size.0 as f32, active_size.1 as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, active_size.0, active_size.1);
            }
            if let Some(planet) = &self.planet {
                self.look.bind_main(&mut pass);
                if part != CityPart::Rest {
                    planet.encode(&mut pass, self, opaque_city, ownership.as_ref(), part == CityPart::Opaque, regional_clusters);
                }
                if part == CityPart::Opaque {
                    if let Some(blades) = planet.blades() { blades.draw(&mut pass, &self.look); }
                } else if !planet.space {
                    if part == CityPart::Rest { planet.draw_plants_rest(self, &mut pass); } // (`--planet-trees`)
                    self.look.draw_sky(&mut pass);
                }
                return;
            }
            pass.set_bind_group(0, &draw_bg, &[]);
            self.look.bind_main(&mut pass); // look
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            // In the fallback the transparent list has a slot only for the objects
            // from `blend_first` on (the first possible glass, static or streamed).
            let slots = [self.object_count, self.object_count - self.blend_first];
            // (`CityClasses`) the opaque list drawn as its classes: the general
            // class in its place, then the street's, landmarks', and optional special lists
            // (for both the standard 1-MRT path and the traced passes' G-buffer path).
            let classes = match part {
                CityPart::All => live_city.map(|c| &c.0).or(self.class_pipelines.as_ref()),
                CityPart::Opaque => control.or(counting).or_else(|| live_city.map_or(self.class_rt_pipelines.as_ref(), |c| c.1.as_ref())),
                CityPart::Rest => None,
            };
            // (perf lab `city_skip`) a bit per class list left out, to time it by subtraction:
            // 0 general, 1 general near a volume, 2 street, 3 street near a volume, 4 landmark,
            // 5 special, 6 glass. 0 (default): all drawn.
            let city_skip = lab::toggle_u32("city_skip", 0);
            let keep = |bit: u32| city_skip & (1 << bit) == 0;
            let mut lists: Vec<(&wgpu::RenderPipeline, u64, u64)> = Vec::with_capacity(base_lists.len() + if classes.is_some() { 6 } else { 0 });
            for &(pipeline, offset, counter) in base_lists {
                match classes {
                    Some(cp) if std::ptr::eq(pipeline, opaque_city) => {
                        let later = (counter == 40) as u64; // the late opaque list: each class's late list
                        let region = n * DRAW_ARGS_BYTES;
                        if keep(0) {
                            lists.push((&cp.general, offset, counter));
                        }
                        if let Some(near) = cp.general_near.as_ref().filter(|_| keep(1)) {
                            // (`VolumeClasses`) the general objects a volume can reach
                            lists.push((near, (11 + later) * region, 4 * (NEAR_WORD as u64 + later)));
                        }
                        if keep(2) {
                            lists.push((&cp.street, (3 + later) * region, 4 * (CLASS_WORD as u64 + later)));
                        }
                        if let Some(near) = cp.street_near.as_ref().filter(|_| keep(3)) {
                            lists.push((near, (13 + later) * region, 4 * (NEAR_WORD as u64 + 2 + later)));
                        }
                        if keep(4) {
                            lists.push((&cp.landmark, (5 + later) * region, 4 * (CLASS_WORD as u64 + 2 + later)));
                        }
                        if let Some(special) = cp.special.as_ref().filter(|_| keep(5)) {
                            lists.push((special, (7 + later) * region, 4 * (CLASS_WORD as u64 + 4 + later)));
                        }
                        if let Some(glass) = cp.glass.as_ref().filter(|_| keep(6)) {
                            lists.push((glass, (9 + later) * region, 4 * (CLASS_WORD as u64 + 6 + later)));
                        }
                    }
                    _ => lists.push((pipeline, offset, counter)),
                }
            }
            // HZB culling builds these lists between the early and late passes.
            // Submit each opaque receiver once, before tracing against this depth.
            let draw_receivers = |pass: &mut wgpu::RenderPass<'_>| {
                let main = replay.is_none() && control.is_none();
                if let Some(p) = self.props.get() {
                    let submitted = p.draw_receivers(pass, &self.look);
                    if main { prop_receivers.set(submitted); }
                }
                if let Some(a) = self.agents.get() {
                    let (cars, people) = a.draw_receivers(pass, &self.look, main && rest_skip & (1 << 5) == 0);
                    if main {
                        car_receivers.set(cars);
                        people_drawn.set(people);
                    }
                }
            };
            let receivers = part == CityPart::Opaque && self.rt_receivers && (!occlusion || late);
            // (`--receivers-first`) the bins draw against a whole depth: behind these too.
            let receivers_first = receivers && binned.is_some() && receivers_first::on();
            if let Some((b, _, frame)) = binned {
                if receivers_first {
                    draw_receivers(&mut pass);
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main(&mut pass);
                    pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                    pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                }
                b.draw(&mut pass, frame, self.cluster_draw.as_ref());
                // Cut-outs have no face there: the classes that can have some once more.
                lists.clear();
                lists.extend(classes.into_iter().flat_map(|c| b.again(c)).map(|(p, region, word)| (p, region * n * DRAW_ARGS_BYTES, 4 * word)));
            }
            let feedback = self.vt_split.as_ref().filter(|split| {
                control.is_none() && full_early() && city_skip == 0
                    // Retaining builders in the managed host is safe. Only
                    // the unchanged pipelines from this renderer are eligible.
                    && split.matches(&lists) && pbr_pipeline::vt_split_feedback() && virtual_texture::enabled()
                    && self.cc0.run_bits() != 0 && self.cc0.active_vt().is_some_and(|vt| vt.ready())
            });
            // (perf lab `rest_skip`) a bit per draw group of the rest pass, left out to time it by
            // subtraction: 0 far layer, 1 far trees, 2 props, 3 ocean life, 4 ground cover,
            // 5 agents, 6 hybrid rooms, 7 far shore, 8 mesh decals, 9 sky. 0 (default): all drawn.
            let skip = if part == CityPart::Rest { rest_skip } else { 0 };
            let on = |bit: u32| skip & (1 << bit) == 0;
            // (`--city-depth-first`) the lists' depth, so the draws below shade only what is seen.
            if part == CityPart::Opaque && self.compact && binned.is_none() && let Some(pairs) = &self.city_solid
                && lab::toggle_u32("city_solid", 1) != 0
                && preview.is_none() && control.is_none() && probe.is_none() && shaded.is_none()
                && let Some(depth) = pairs.of(lists.iter().map(|l| l.0))
            {
                if let Some(visibility) = &ownership {
                    pass.set_bind_group(2, visibility, &[]);
                }
                for (depth, &(_, offset, counter)) in depth.iter().zip(&lists) {
                    pass.set_pipeline(depth);
                    let list = city_list(counter);
                    let bound = fb.map(|m| m.city[[0, 2, 1][list.min(2)]]).or_else(|| city_bounds.as_ref().map(|b| b[list]));
                    draw_compacted(&mut pass, bound, self.main_lists.as_ref(), list, &self.draw_buf, offset, &self.counter_buf, counter, self.object_count);
                    if let Some(c) = &self.cluster_draw { c.draw(&mut pass, offset, &self.index_buf); }
                }
            }
            for (i, &(pipeline, offset, counter)) in lists.iter().enumerate() {
                if i > 0 && let Some(p) = probe.as_ref().filter(|p| p.split()) {
                    drop(pass);
                    for attachment in attachments.iter_mut().flatten() {
                        attachment.ops.load = wgpu::LoadOp::Load;
                    }
                    pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("city-probe-resume"),
                        color_attachments: &attachments,
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: active_depth,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: p.timestamps(i + 1 == lists.len()),
                        occlusion_query_set: grass.map(|g| &g.queries),
                        multiview_mask: None,
                    });
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main(&mut pass);
                    pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                    pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                }
                if std::ptr::eq(pipeline, active_blend) {
                    let draw_far = |pass: &mut wgpu::RenderPass<'_>| {
                        if !ug.no_sky_portal
                            && on(0)
                            && let Some(h) = self.hlod.get()
                        {
                            // the far layer after the opaque city (the late pass with occlusion), before the sky.
                            h.draw(pass, fb.map(|m| m.hlod.unwrap_or(0))); // (the bounded draws: its bound)
                            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        }
                        if !ug.no_sky_portal
                            && on(1)
                            && let Some(t) = self.hlod_trees.get()
                        {
                            t.draw(pass, fb.map(|m| m.trees.unwrap_or(0))); // stage 4, the distant trees (the bounded draws: their bound)
                        }
                    };
                    // (`--rest-far-last`; rest_order.rs) behind the near things' depth
                    let mut far_late = part != CityPart::Opaque && rest_order::far_last();
                    if !far_late {
                        draw_far(&mut pass);
                    }
                    if on(2)
                        && let Some(p) = self.props.get()
                    {
                        // the street props after the opaque city (late pass with occlusion).
                        if let Some(pipes) = preview.and_then(reload::Version::props) {
                            p.draw_with(&mut pass, &self.look, pipes.each_ref());
                        } else if part == CityPart::Rest && self.rt_receivers {
                            p.draw_rest(&mut pass, &self.look);
                        } else {
                            p.draw(&mut pass, &self.look);
                        }
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if !ug.below_street
                        && on(3)
                        && let Some(ocean) = self.ocean_life.get()
                        && ocean.draw(&mut pass, &self.look)
                    {
                        // (its sediment blends over what is there)
                        if far_late {
                            pass.set_bind_group(0, &draw_bg, &[]);
                            self.look.bind_main(&mut pass);
                            draw_far(&mut pass);
                            far_late = false;
                        }
                        pass.set_bind_group(0, &draw_bg, &[]);
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if !ug.no_sky_portal && on(4) && self.groundcover.draw_sampled(&mut pass, &self.look, grass) {
                        // the ground cover after the props; the city buffers again if it bound its own.
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if far_late {
                        // The ground cover bound groups of its own.
                        pass.set_bind_group(0, &draw_bg, &[]);
                        self.look.bind_main(&mut pass);
                        draw_far(&mut pass);
                        rest_order::DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if on(5)
                        && let Some(a) = self.agents.get()
                    {
                        // moving things after the opaque city, then the city buffers again.
                        if let Some(pipes) = preview.and_then(reload::Version::agents) {
                            a.draw_preview(&mut pass, &self.look, &pipes[0], false);
                        } else if part == CityPart::Rest && self.rt_receivers {
                            a.draw_rest(&mut pass, &self.look, car_rt_bg, people_drawn.get());
                        } else {
                            a.draw_opaque_rt(&mut pass, &self.look, car_rt_bg);
                        }
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if !ug.no_sky_portal
                        && on(6)
                        && let Some(hr) = &self.hybrid_rooms
                    {
                        // (`--hybrid-rooms`) Tier A real 3D interior rooms after opaque city, ahead of sky & glass.
                        hr.draw(&mut pass, &draw_bg, &self.look);
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if !ug.no_sky_portal
                        && on(7)
                        && let Some(f) = self.farshore.get().filter(|_| self.farshore_active())
                    {
                        // the far terrain behind the city (its depth past the far plane), before the sky and the sea.
                        f.draw(&mut pass, &self.look);
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if let Some(md) = self.mesh_decals.get().filter(|m| on(8) && m.count() > 0 && pbr_pipeline::decals_by_cause()) {
                        md.draw(&mut pass);
                        pass.set_bind_group(0, &draw_bg, &[]);
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    if let Some(fx) = self.tyre_fx.get().filter(|f| on(8) && f.live()) {
                        fx.draw(&mut pass);
                        pass.set_bind_group(0, &draw_bg, &[]);
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    }
                    // the sky where nothing opaque was drawn, before the glass.
                    if let Some(v) = preview {
                        self.look.draw_sky_with(&mut pass, v.sky().unwrap_or(&self.look.sky_pipeline));
                        v.draw_models(&mut pass, &draw_bg, &self.look);
                        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    } else if let Some(sky) = live_game.as_ref().and_then(|g| g.sky.as_ref()) {
                        self.look.draw_sky_with(&mut pass, sky);
                    } else if on(9) {
                        self.look.draw_sky(&mut pass);
                    }
                    pass.set_bind_group(0, &draw_bg, &[]);
                    if water_on {
                        continue; // the glass after the water pass
                    }
                    if !ug.no_sky_portal
                        && let Some(l) = far_lights
                    {
                        // stage 3, the far lamps over the sky and the city (with water: after the water pass).
                        self.look.bind_main(&mut pass);
                        l.draw(&mut pass, active_depth);
                        if let Some(c) = self.far_cars.get() {
                            c.draw(&mut pass);
                        }
                    }
                }
                if std::ptr::eq(pipeline, active_blend) && split_glass {
                    drop(pass);
                    if let Some(target) = backdrop.as_ref().filter(|_| control.is_none()) {
                        capture_backdrop(enc, target);
                    }
                    for attachment in attachments.iter_mut().flatten() { attachment.ops.load = wgpu::LoadOp::Load; }
                    pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("glass over opaque background"), color_attachments: &attachments,
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: active_depth, depth_ops: (!read_glass_depth).then_some(wgpu::Operations {
                                load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store,
                            }), stencil_ops: None,
                        }),
                        timestamp_writes: glass_end.take(), occlusion_query_set: grass.map(|g| &g.queries), multiview_mask: None,
                    });
                    if drs_subrect {
                        pass.set_viewport(0.0, 0.0, active_size.0 as f32, active_size.1 as f32, 0.0, 1.0);
                        pass.set_scissor_rect(0, 0, active_size.0, active_size.1);
                    }
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main(&mut pass);
                    pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                    pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                }
                if use_blend_rt && std::ptr::eq(pipeline, active_blend) {
                    if let Some(bg) = &blend_rt_draw_bg {
                        pass.set_bind_group(0, bg, &[]);
                    }
                    if let Some(scene) = &self.rt_scene {
                        pass.set_bind_group(2, scene.city_blend_bind_group(), &[]);
                    }
                    if let Some(g) = &glass_hit {
                        pass.set_bind_group(3, &g.bg, &[]);
                    }
                }
                if let Some(visibility) = &ownership && !std::ptr::eq(pipeline, active_blend) {
                    pass.set_bind_group(2, visibility, &[]);
                }
                // The active comparison uses the exact original handles on
                // every unselected list. Never substitute a live reload or a
                // production pass. Only the bounded early pass is admitted.
                if control.is_some() && let Some(private) = probe.as_ref().and_then(|p| p.private_group(counter)) {
                    pass.set_bind_group(0, private, &[]);
                }
                let (pipeline, writer) = if let Some(split) = feedback {
                    split.pipelines.pair(self.class_rt_pipelines.as_ref().unwrap(), virtual_texture::split::PARTIAL, counter)
                } else if control.is_some() && city_probe::writer_cost() {
                    // Only a private redraw may suppress a feedback writer.
                    // Always keep the actual reader and original street-near.
                    let trial = probe.as_ref().expect("private VT redraw");
                    let (reader, writer) = self.vt_split.as_ref().unwrap().pipelines.pair(
                        self.class_rt_pipelines.as_ref().unwrap(), virtual_texture::split::PARTIAL, counter,
                    );
                    (reader, writer.filter(|_| trial.private_writer(counter)))
                } else if let Some(mask) = probe.as_ref().and_then(|p| p.draw_mask(control.is_some())) {
                    self.vt_control.as_ref().unwrap().pair(self.class_rt_pipelines.as_ref().unwrap(), mask, counter)
                } else { (pipeline, None) };
                // This laboratory choice never removes a writer, changes a
                // reader or replaces the original street-near pipeline.
                let writer = if writer.is_some()
                    && let Some(batch) = self.vt_split.as_ref().and_then(|s| s.batch.as_ref())
                    && probe.as_deref_mut().is_some_and(|p| p.street_batch(control.is_some(), counter))
                {
                    Some(batch)
                } else { writer };
                let (pipeline, writer) = if let Some(keys) = shaded {
                    (keys.for_draw(pipeline), writer.map(|p| keys.for_draw(p)))
                } else { (pipeline, writer) };
                pass.set_pipeline(writer.unwrap_or_else(|| preview.map_or(pipeline, |v| v.city(pipeline))));
                if let Some((g, frame)) = glass_runs.as_ref().filter(|_| replay.is_none() && std::ptr::eq(pipeline, active_blend)) {
                    g.draw(&mut pass, active_blend, frame);
                    if control.is_none() {
                        glass_runs::submission::draw(self, false, Some(frame), None);
                    }
                } else if self.compact {
                    // the emulation's list for the count word: opaque 0, transparent 1, late opaque 10,
                    // the classes' from CLASS_WORD (the bounded draws, which keep the classes together:
                    // early / only opaque, glass, late opaque).
                    let list = city_list(counter);
                    let bound = fb.map(|m| m.city[[0, 2, 1][list.min(2)]]).or_else(|| city_bounds.as_ref().map(|b| b[list]));
                    if let Some(p) = probe.as_deref_mut() {
                        p.record(counter, offset, bound.expect("probe requires bounded draws").min(self.object_count));
                    }
                    if let (Some(lanes), Some(bound)) = (&mut late_routes, bound) {
                        lanes.push((counter, offset, bound.min(self.object_count)));
                    }
                    if writer.is_some() {
                        // Issue feedback first against the pre-class depth.
                        // The writer cannot change any color or depth target.
                        // The subsequent reader alone produces the image.
                        if let Some(split) = feedback {
                            if bound.is_some_and(|n| n.min(self.object_count) > 0) {
                                split.record(counter);
                                if let Some(p) = probe.as_deref_mut() {
                                    p.record_production_writer(counter);
                                }
                            }
                        } else {
                            probe.as_deref_mut().expect("active split trial").record_writer();
                        }
                        draw_compacted(&mut pass, bound, self.main_lists.as_ref(), list, &self.draw_buf, offset, &self.counter_buf, counter, self.object_count);
                        pass.set_pipeline(pipeline);
                    }
                    if counter != 4 && replay.is_none() && control.is_none() && binned.is_none() {
                        hlod::observer::record_opaque(self.object_count, offset, counter, bound);
                    }
                    draw_compacted(&mut pass, bound, self.main_lists.as_ref(), list, &self.draw_buf, offset, &self.counter_buf, counter, self.object_count);
                    if counter == 4 && replay.is_none() && control.is_none() {
                        glass_runs::submission::draw(self, false, None, bound);
                    }
                } else {
                    let k = (offset != 0) as usize;
                    match &frame_ranges {
                        // the blocks of slots the cull can fill, in slot order (draw_ranges)
                        Some(fr) => draw_ranges::draw(&mut pass, &self.draw_buf, offset, if k == 0 { &fr.0 } else { &fr.1 }),
                        None => {
                            if slots[k] > 0 {
                                pass.multi_draw_indexed_indirect(&self.draw_buf, offset, slots[k]);
                            }
                        }
                    }
                }
                if let Some(c) = &self.cluster_draw { c.draw(&mut pass, offset, &self.index_buf); }
            }
            if receivers && !receivers_first {
                draw_receivers(&mut pass);
            }
            // The water pass that normally draws the glass has read-only depth.
            if last && replay.is_none() && control.is_none() && let Some(a) = self.agents.get() {
                a.draw_film_depth(&mut pass, &self.look);
            }
            if last && !water_on {
                if let Some(a) = self.agents.get() {
                    if let Some(pipes) = preview.and_then(reload::Version::agents) {
                        a.draw_preview(&mut pass, &self.look, &pipes[1], true);
                    } else {
                        a.draw_glass_rt(&mut pass, &self.look, car_rt_bg);
                    }
                }
                if let Some(p) = self.props.get() { p.draw_boat_glass(&mut pass, &self.look); }
                if let Some(l) = self.landmarks.get().filter(|_| !wire_overlay) {
                    // the wire members where the glass is drawn.
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main(&mut pass);
                    l.draw_wires(&mut pass);
                }
                if fold_wires {
                    if let Some(p) = self.props.get() {
                        p.draw_wires_in_pass(&mut pass, &self.look);
                    }
                }
            }
            if let Some(p) = probe {
                drop(pass);
                p.capture(self, enc, active_depth, &attachments, control.is_some());
            } else if let Some(lanes) = late_routes {
                drop(pass);
                city_probe::capture_late_routes(self, enc, lanes);
            }
        };
        // (`--city-bins`) the lists as faces: the depth, and what each pixel shows
        let city_faces = |enc: &mut wgpu::CommandEncoder, late: bool, tsw: Option<(&wgpu::QuerySet, u32)>| {
            let (b, bounds, frame) = bins.as_ref().expect("a frame by bins");
            let mut pass = b.faces(enc, frame, active_depth, late, tsw);
            pass.set_bind_group(0, &draw_bg, &[]);
            self.look.bind_main(&mut pass);
            if let Some(visibility) = self.cluster_draw.as_ref().and_then(|c| c.material_bindings()) {
                pass.set_bind_group(2, &visibility, &[]);
            }
            pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            let ownership = clustered.as_ref().and_then(|_| self.cluster_draw.as_ref()?.material_bindings());
            // what the early lists' clusters left to the late pass, before the late lists
            if late && let Some((c, f, early)) = &clustered {
                for group in 0..*early {
                    c.draw(&mut pass, f, true, group);
                }
                if let Some(visibility) = &ownership {
                    pass.set_bind_group(2, visibility, &[]);
                }
            }
            for (at, (cuts, region, word)) in b.lists(late).enumerate() {
                let list = city_list(4 * word);
                pass.set_pipeline(frame.faces(cuts));
                draw_compacted(&mut pass, Some(bounds[list]), self.main_lists.as_ref(), list, &self.draw_buf, region * self.object_count as u64 * DRAW_ARGS_BYTES, &self.counter_buf, 4 * word, self.object_count);
                if let Some((c, f, early)) = &clustered {
                    c.draw(&mut pass, f, late, if late { early + at } else { at });
                    if let Some(visibility) = &ownership {
                        pass.set_bind_group(2, visibility, &[]);
                    }
                }
            }
        };
        // Previews can replay the same lists with different geometry.
        // Only filter draws when visibility describes every consumer.
        let issued = self.cluster_draw.as_ref().filter(|c| c.raster.is_some())
            .filter(|_| self.planet.is_none() && previews.is_empty() && live_city.is_none()
                && lab::toggle_u32("city_skip", 0) == 0
                && (self.compact || frame_ranges.is_none()))
            .map(|_| {
                let mut limits = [u32::MAX; 16];
                if self.compact {
                    for (list, limit) in limits[..city_draws::FIRST_NEAR + 4].iter_mut().enumerate() {
                        *limit = fb.map(|m| m.city[[0, 2, 1][list.min(2)]])
                            .or_else(|| city_bounds.as_ref().map(|b| b[list]))
                            .unwrap_or(self.object_count).min(self.object_count);
                    }
                }
                limits
            });
        let first = if rt.is_some() { CityPart::Opaque } else { CityPart::All };
        let mut shading_active = self.cluster_draw.as_ref().is_some_and(|c| {
            c.submit_visible(enc, &draw_bg, self, active_size, !occlusion, issued)
        });
        if occlusion {
            // Both the original-vs-original and active split trials restore
            // the writable prefix. Production clears all attachments before
            // HZB, late culling and any consumer of the camera framebuffer.
            let control = if self.city_probe.is_some() && city_probe::vt_null() {
                self.class_rt_pipelines.as_ref()
            } else if self.city_probe.is_some() && city_probe::writer_cost() {
                self.class_rt_pipelines.as_ref().filter(|cp| {
                    self.vt_split.as_ref().is_some_and(|s| s.matches_classes(cp))
                        && pbr_pipeline::vt_split_feedback() && virtual_texture::enabled()
                })
            } else { self.vt_control.as_ref().map(|c| &c.read) };
            if let Some(control) = control && self.cc0.is_on() == city_probe::vt_split() && self.cc0.attached() {
                city_pass(enc, false, false, first, ts.map(|(q, b)| (q, b + 2)), None, Some(control));
                if city_probe::vt_partial() || city_probe::writer_cost() {
                    // An attribution frame uses two private class passes. The
                    // ordinary global comparison declines this second call.
                    city_pass(enc, false, false, first, ts.map(|(q, b)| (q, b + 2)), None, Some(control));
                }
            }
            if bins.is_some() {
                if let Some((c, f, _)) = &clustered {
                    c.early(enc, f);
                }
                city_faces(enc, false, ts.map(|(q, b)| (q, b + 2)));
            } else {
                city_pass(enc, false, false, first, ts.map(|(q, b)| (q, b + 2)), None, None);
            }
            self.cut_frame(enc, split_finish::at::EARLY);
            {
                if look::shader_features().drs {
                    self.occlusion.set_active_size(&self.queue, active_depth, active_size);
                }
                let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(b + Q_OCCLUSION),
                    end_of_pass_write_index: Some(b + Q_OCCLUSION + 1),
                });
                frame_order::before(enc, "hzb+cull-late");
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hzb+cull-late"), timestamp_writes: tw });
                self.occlusion.build(&mut pass, active_depth, |pass, hzb_bg| {
                    pass.set_pipeline(&self.late_pipeline);
                    pass.set_bind_group(0, &self.cull_bg, &[]);
                    pass.set_bind_group(1, hzb_bg, &[]);
                    pass.dispatch_workgroups(self.object_count.div_ceil(64), 1, 1);
                    if let Some((g, frame)) = &glass_runs {
                        g.place(pass, frame);
                        glass_runs::submission::scatter(self);
                    }
                    if let Some(c) = &self.cluster_draw { c.encode(pass); }
                    if let Some(p) = self.props.get() {
                        p.cull_camera(pass, hzb_bg); // the camera view against this frame's pyramid
                    }
                    if !ug.no_sky_portal {
                        self.groundcover.cull_camera(pass, hzb_bg);
                    }
                    if let Some(a) = self.agents.get() {
                        a.cull_camera(pass, hzb_bg); // moving agents against this frame's pyramid
                    }
                    if !ug.no_sky_portal
                        && let Some(hr) = &self.hybrid_rooms
                    {
                        hr.cull_camera(pass, hzb_bg); // (`--hybrid-rooms`) Tier A 3D rooms against this frame's pyramid
                    }
                    if let Some(w) = water {
                        w.cull_hzb(pass, hzb_bg); // the grid patches against this frame's pyramid
                    }
                    if !ug.no_sky_portal
                        && let Some(h) = self.hlod.get()
                    {
                        h.encode_cull(pass, Some(hzb_bg)); // the far cells against this frame's pyramid
                    }
                    if !ug.no_sky_portal
                        && let Some(t) = self.hlod_trees.get()
                    {
                        t.encode_cull(pass, Some(hzb_bg)); // stage 4, the tree blocks against it too
                    }
                    if let Some((c, f, _)) = &clustered {
                        c.late(pass, f, hzb_bg); // (`--city-clusters`) the kit's clusters against this frame's pyramid
                    }
                });
            }
            if let Some(c) = &self.cluster_draw {
                // Both phases must run, even if the early phase already dispatched.
                shading_active |= c.submit_visible(enc, &draw_bg, self, active_size, true, issued);
            }
            if let Some((b, bounds, frame)) = &bins {
                city_faces(enc, true, None);
                if let Some((c, f, _)) = &clustered {
                    c.restore(enc, f);
                }
                let most = [false, true].into_iter().flat_map(|late| b.lists(late)).map(|(_, _, word)| bounds[city_list(4 * word)]);
                b.sort(enc, frame, most.max().unwrap_or(0));
            }
            city_pass(enc, true, rt.is_none(), first, ts.map(|(q, b)| (q, b + Q_LATE_DRAW)), None, None);
        } else {
            city_pass(enc, false, rt.is_none(), first, ts.map(|(q, b)| (q, b + 2)), None, None);
            // The occlusion slots are still written (empty passes), so every
            // query a frame resolves is defined.
            if let Some((q, b)) = ts {
                for slot in [Q_OCCLUSION, Q_LATE_DRAW] {
                    enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("occlusion off"),
                        timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + slot), end_of_pass_write_index: Some(b + slot + 1) }),
                    });
                }
            }
        }
        bin_draw.record();
        if city_view && let Some(c) = &self.cluster_draw {
            if shading_active && scene_light::enabled() && devlog::enabled() {
                let opaque = bins.as_ref().map(|(_, _, frame)| frame.opaque_ids());
                c.audit_camera(enc, &draw_bg, self, active_depth, active_size, opaque);
            }
            c.camera_feedback(enc, origin, shading_active, Some(bin_draw));
        }
        if city_view && rest_meas & 2 == 0 && let Some(p) = self.props.get() {
            p.foliage_feedback(enc);
        }
        if let Some(planet) = &self.planet { planet.plant_feedback(self, enc); } // (`--planet-trees`)
        self.request_virtual_pages(enc, active_depth, drs_active_size.unwrap_or(render_size), lts);
        self.cut_frame(enc, split_finish::at::OPAQUE);
        // (`--glass-reproject`) the RT G-buffer's normal and the glass's traced reflection for the resolve
        let samples = self.light_samples.get();
        if let Some(m) = samples {
            m.begin();
            m.capture(enc, "raster", &hdr);
        }
        let mut glass_reproject: Option<(wgpu::TextureView, wgpu::TextureView)> = None;
        let mut probes_ready = false;
        let mut grid_cells = None;
        if let Some((scene, comp, _)) = &rt {
            // The hero bounce can read hit cells before GI begins. Revoke
            // obsolete light here for all consumers. Split DI owns primary
            // direct lighting independently of local light on secondary hits.
            let cells = self.rt_gi.as_ref().and_then(|gi| gi.hit_cells());
            let native_field = self.radiance_cache.as_ref().is_some_and(|rc| rc.lumen_radiance_cache_active());
            let sources = if self.rt_gi.is_some() || self.rt_reflect.is_some() || native_field {
                rt_gi::lumen::hit_cache::local_sources(&self.look, self.planet.is_some())
            } else { Default::default() };
            if let Some(cells) = cells {
                cells.local_sources(enc, sources.clone());
            }
            // (`--radiance-cache`) update the 3-cascade toroidal DDGI radiance cache before
            // `rt_gi`, `rt_reflect`, and `rt_composite` sample it this frame.
            if let (Some(rc), Some((_, eye, _, _))) = (&self.radiance_cache, self.look.current_camera()) {
                let frame_idx = self.rc_frame.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Lite and ReSTIR can still sample the native field and surface atlas.
                let update_probes = !lab::leaves_out(lab::part::RADIANCE_CACHE);
                let choice = one_light_cache::frame_choice(
                    self.rt_gi.as_ref().is_some_and(|g| g.lumen_lite_active() || g.lumen_restir_gather_active())
                        || (!ug.below_street && water.is_some_and(|w| w.wants_probes(eye))),
                    update_probes,
                );
                probes_ready = choice.probes_ready;
                let idle = choice.idle;
                if idle || lab::leaves_out(lab::part::SURFACE_CACHE) {
                    lighting::empty_span(enc, probe_ts, lighting::Q_LUMEN_CARDS, "Lumen surface cache (left out)");
                    lighting::empty_span(enc, probe_ts, lighting::Q_LUMEN_RADIOSITY, "Lumen radiosity (left out)");
                } else if rc.lumen_radiance_cache_active() {
                    scene.refresh_lumen_surface_cache(enc, probe_ts);
                }
                if idle || !update_probes {
                    lighting::empty_span(enc, probe_ts, lighting::Q_LUMEN_RADIANCE, "radiance cache (left out)");
                    lighting::empty_span(enc, probe_ts, lighting::Q_LUMEN_REVALIDATE, "radiance cache check (left out)");
                } else {
                    rc.encode_observed_with_look(&self.queue, enc, eye, scene, &self.look, ug.below_street, frame_idx, sources.clone(), probe_ts);
                }
                if let Some(w) = water {
                    // (`--one-light-cache`) probes that have not filled since a stop are not read
                    if probes_ready {
                        w.resolve_water_gi(enc, scene, rc, eye, frame_idx);
                    } else {
                        w.invalidate_water_gi();
                    }
                }
                // (`--hero-bounce-light`) the near people are drawn after the composite
                if let Some(h) = self.agents.get().and_then(|a| a.hero()) {
                    h.encode_bounce_light(enc, scene, rc, self.rt_gi.as_ref().and_then(|g| g.hit_cells()).map(|c| c.lookup()));
                }
            }
            let rc_bg = self.radiance_cache.as_ref().map(|rc| rc.sample_bind_group());
            let rc_debug = self.radiance_cache.as_ref().map_or(0, |rc| rc.config.debug_mode);
            // (`--rt-gi`, `--rt-reflect`, `--path-trace`, `--glass-rt`, `--radiance-cache`) trace against the scene
            // updated before the opaque city pass, composite onto the opaque city, then draw the rest over it.
            if look::shader_features().drs {
                if let Some(g) = &self.rt_gi {
                    g.set_active_size(drs_active_size);
                }
                if let Some(r) = &self.rt_reflect {
                    r.set_active_size(drs_active_size);
                }
                if let Some(sh) = &self.rt_shadow {
                    sh.set_active_size(drs_active_size);
                }
                comp.set_active_size(drs_active_size);
            }
            let gb = |slot| comp.view(slot);
            // (`--sharc` / `--realtime-pt`) update world-space Spatial Hash Radiance Cache before
            // the multi-bounce path tracer queries it on terminal bounces this frame.
            frame_order::mark(enc, frame_order::BEFORE_CACHE);
            match (&self.rt_sharc, self.look.current_camera(), gb(rt_composite::GSlot::N)) {
                (Some(sh), Some((_, eye, _, _)), Some(n)) => {
                    sh.encode(enc, scene, eye, active_depth, &n, drs_active_size, lts);
                }
                _ => lighting::empty_span(enc, lts, lighting::Q_RT_SHARC, "rt-sharc (off)"),
            }
            let sharc_bg = self.rt_sharc.as_ref().map(|sh| sh.sample_bind_group());
            // (`--restir-di` / `--path-trace` / `--realtime-pt`) pre-composite moving-agent velocity
            // pass into `t.vel` against read-only static-city depth so RT temporal stages detect
            // moving vehicles/pedestrians (shadows, GI, reflections, and wakes) with zero extra targets.
            let pre_vel = if self.rt_restir_di.is_some() || self.rt_path_trace.is_some() || self.lumen_depths.is_some() {
                self.look.sky.encode_pre_velocity(enc, &self.look, self.agents.get().filter(|_| self.planet.is_none()), active_depth, render_size, out_size, look::HDR_FORMAT, active_size, drs_subrect, lts)
            } else {
                lighting::empty_span(enc, lts, lighting::Q_RT_PRE_VEL, "rt-pre-vel (off)");
                None
            };
            // (`--strand-record-early`) the strand hair's fragments, beside the traced passes
            if let Some(hero) = resolved_scalp.filter(|_| scaled_depth.is_none()) {
                hero.record_resolved_scalp(enc, &self.look, active_depth);
            }
            // (`--restir-di` / `--realtime-pt`) spatiotemporal reservoir resampling for shadowed
            // direct illumination across all active local lights + interior fixtures.
            let di = match (&self.rt_restir_di, gb(rt_composite::GSlot::N), gb(rt_composite::GSlot::B), gb(rt_composite::GSlot::C), gb(rt_composite::GSlot::D)) {
                (Some(rdi), Some(n), Some(b), Some(c), Some(d)) => rdi.encode(enc, scene, &self.look, active_depth, &n, &b, &c, &d, pre_vel.as_ref(), comp.compact_ab, drs_active_size, lts),
                _ => {
                    lighting::empty_span(enc, lts, lighting::Q_RT_RESTIR_DI, "rt-restir-di (off)");
                    None
                }
            };
            // (`--path-trace` / `--realtime-pt`) the multi-bounce path tracer takes the one-bounce GI's
            // place (and when `--pt-specular` is active, also replaces half-res `rt_reflect` under `Q_RT_REFLECT`).
            let pt = self.rt_path_trace.as_ref().map(|p| match (gb(rt_composite::GSlot::N), gb(rt_composite::GSlot::B), gb(rt_composite::GSlot::C), gb(rt_composite::GSlot::D)) {
                (Some(n), Some(b), Some(c), Some(d)) => p.encode_full(enc, scene, &self.look, active_depth, &n, &b, &c, &d, pre_vel.as_ref(), sharc_bg, drs_active_size, lts),
                _ => {
                    lighting::empty_span(enc, lts, lighting::Q_RT_GI, "rt-pt (no gbuf)");
                    if p.has_pt_specular() {
                        lighting::empty_span(enc, lts, lighting::Q_RT_REFLECT, "rt-pt-spec (no gbuf)");
                    }
                    None
                }
            });
            let pt_spec_ran = self.rt_path_trace.as_ref().is_some_and(|p| p.has_pt_specular());
            // Select the receivers once. The path tracer may replace one or both
            // passes, and a reflection needs two more G-buffer views than GI.
            let normal = gb(rt_composite::GSlot::N);
            let environment = gb(rt_composite::GSlot::C);
            let gi_inputs = self.rt_gi.as_ref().filter(|_| pt.is_none()).zip(normal.as_ref());
            let reflections_omitted = self.rt_reflect.is_some() && lab::leaves_out(lab::part::REFLECTIONS);
            let reflection_inputs = self.rt_reflect.as_ref()
                .filter(|_| !pt_spec_ran && !reflections_omitted)
                .and_then(|r| Some((r, normal.as_ref()?, environment.as_ref()?, gb(rt_composite::GSlot::D)?)));
            // A skipped trace breaks the denoiser's history and retires this
            // view's glass target, including when Lumen is off.
            if reflection_inputs.is_none() && let Some(r) = &self.rt_reflect {
                r.skip_frame(if pt_spec_ran { "pt_specular" } else if reflections_omitted { "reflections_omitted" } else { "missing_gbuffer" });
            }
            let lumen_screen = self.lumen_depths.as_ref().and_then(|depths| {
                // A skipped reader's last camera no longer matches the shared
                // depth, even when the other reader keeps that depth current.
                if gi_inputs.is_none() && let Some(g) = self.rt_gi.as_ref().filter(|g| g.lumen_screen_trace_active()) {
                    g.invalidate_lumen_history();
                }
                let depths = depths.for_receivers(
                    gi_inputs.is_some_and(|(g, _)| g.lumen_screen_trace_active()),
                    reflection_inputs.as_ref().is_some_and(|(r, ..)| r.lumen_screen_trace_active()),
                )?;
                if !scene.live() || self.look.current_camera().is_none()
                    || normal.as_ref().is_none_or(|n| n.texture().size() != active_depth.texture().size()) {
                    depths.invalidate();
                    return None;
                }
                Some(depths.encode(enc, active_depth, active_size, pre_vel.as_ref(), probe_ts, samples))
            });
            let view_sources = rt_gi::lumen::hit_cache::ViewSources::new(sources);
            let gi = match gi_inputs {
                Some((g, n)) => {
                    let finish = environment.as_ref().filter(|_| g.directional);
                    g.encode_with_finish(enc, scene, &self.look, active_depth, n, finish, rc_bg, lts, probe_ts,
                        lumen_screen.as_ref(), samples,
                        (self.planet.is_none() && g.history_active()).then(|| [self.vis_writes(), self.vis_added()]), groom_start, &view_sources)
                }
                None if pt.is_some() => None,
                None => {
                    lighting::empty_span(enc, lts, lighting::Q_RT_GI, "rt-gi (off)");
                    None
                }
            };
            // A skipped gather can leave last view's submission in the GI state.
            if gi.is_some() && (sky_visibility::active() || lumen_haze::wanted()) {
                grid_cells = self.rt_gi.as_ref().and_then(rt_gi::lumen::hit_cache::grid_lookup);
            }
            let refl = match reflection_inputs {
                Some((r, n, c, d)) => r.encode_with_screen(enc, scene, &self.look, active_depth, n, c, &d, lts, probe_ts, lumen_screen.as_ref(), &view_sources),
                None if pt_spec_ran => {
                    lighting::empty_span(enc, lts, lighting::Q_RT_GLASS, "rt-glass (pt-spec)");
                    None
                }
                None => {
                    lighting::empty_span(enc, lts, lighting::Q_RT_REFLECT, "rt-reflect (off)");
                    lighting::empty_span(enc, lts, lighting::Q_RT_GLASS, "rt-glass (off)");
                    None
                }
            };
            let shad = match (&self.rt_shadow, gb(rt_composite::GSlot::N)) {
                (Some(sh), Some(n)) if !lab::leaves_out(lab::part::SUN_SHADOW) => sh.encode_with_samples(enc, scene, &self.look, active_depth, &n, lts, samples),
                _ => {
                    if let Some(sh) = &self.rt_shadow { sh.retire_wind_observation(); }
                    lighting::empty_span(enc, lts, lighting::Q_RT_SHADOW, "rt-shadow (off)");
                    None
                }
            };
            if let Some(m) = samples {
                use rt_composite::GSlot;
                for (slot, label) in [(GSlot::N, "normal"), (GSlot::A, "indirect"), (GSlot::B, "diffuse_factor"),
                                      (GSlot::C, "environment"), (GSlot::D, "specular_factor"), (GSlot::K, "direct")] {
                    if let Some(view) = gb(slot) { m.capture(enc, label, &view); }
                }
                if let Some((color, depth)) = &refl {
                    m.capture(enc, "ray_radiance", color);
                    m.capture(enc, "ray_depth", depth);
                    if let Some(pass) = self.rt_reflect.as_ref() {
                        m.capture_reflection(enc, pass, color);
                    }
                }
                if m.wall_diagnostics() && let Some((color, depth)) = &shad {
                    m.capture(enc, "sun_visibility", color);
                    m.capture(enc, "sun_depth", depth);
                }
            }
            let gi_in = self.rt_gi.as_ref().zip(gi.as_ref()).map(|(g, (r, z))| g.composite_input(r, z));
            let mut refl_in = self.rt_reflect.as_ref().zip(refl.as_ref()).map(|(p, (r, z))| p.composite_input(r, z));
            let shad_in = self.rt_shadow.as_ref().zip(shad.as_ref()).map(|(sh, (r, z))| sh.composite_input_for_view(r, z, scene.regional));
            let di_in = self.rt_restir_di.as_ref().zip(di.as_ref()).map(|(rdi, (r, z))| rdi.composite_input(r, z));
            let glass_view = self.rt_reflect.as_ref().zip(refl.as_ref()).and_then(|(r, _)| r.glass_view());
            if crate::look::shader_features().glass_reproject {
                glass_reproject = gb(rt_composite::GSlot::N).zip(glass_view.clone());
            }
            let restir_view = self.restir_di.as_ref().filter(|_| !lab::leaves_out(lab::part::LAMPS)).and_then(|rdi_m| {
                let (vp, eye, _, _) = self.look.current_camera()?;
                let (gb_a, gb_b, gb_n) = (gb(rt_composite::GSlot::A)?, gb(rt_composite::GSlot::B)?, gb(rt_composite::GSlot::N)?);
                // Read the sky producer before locking DI. Without post,
                // the sky history flag is permanently unavailable.
                let sky_cut = self.look.sky.options().any_post() && self.look.sky.is_reset_frame();
                let mut st = rdi_m.lock().unwrap();
                st.pass.observe_view(Some(active_size), sky_cut);
                let cur_vp = vp.to_cols_array_2d();
                let prev_vp = st.prev_vp;
                let frame_idx = st.frame_idx;
                st.frame_idx = frame_idx.wrapping_add(1);
                let dev = st.device.clone();
                st.pass.encode(
                    &dev,
                    &self.queue,
                    enc,
                    scene,
                    scene.bind_group(),
                    active_depth,
                    &gb_a,
                    &gb_b,
                    &gb_n,
                    cur_vp,
                    prev_vp,
                    eye.to_array(),
                    frame_idx,
                    lts,
                );
                st.prev_vp = cur_vp;
                st.pass.record_receivers(frame_idx, prop_receivers.get(), car_receivers.get(), people_drawn.get(), refl_in.is_some());
                Some(st.pass.view().clone())
            });
            if let Some(m) = samples {
                m.capture_di(enc, restir_view.as_ref(), scene_light::enabled(), active_size);
            }
            if restir_view.is_none() {
                // No camera or an unavailable G-buffer bypasses encode.
                self.invalidate_ordered_di();
                lighting::empty_span(enc, lts, lighting::Q_RESTIR_DI, "restir-di (off)");
            }
            match (&self.rt_path_trace, &pt) {
                (Some(p), Some(pt_opt)) => {
                    let pt_in = pt_opt.as_ref().map(|o| p.composite_input(&o.gi.0, &o.gi.1));
                    if let Some(o) = pt_opt.as_ref() {
                        if let Some((sr, sz)) = &o.spec {
                            refl_in = Some(p.specular_composite_input(sr, sz));
                        }
                    }
                    comp.encode_path_trace_full(enc, active_depth, &hdr, pt_in, refl_in, glass_view.as_ref(), shad_in, di_in, rc_bg, rc_debug, restir_view.as_ref(), scene.interior_box_gpu(), lts);
                }
                _ => {
                    comp.set_room_shade(self.rt_contact.as_ref().and_then(|c| c.room_shade()));
                    comp.encode_all_full(enc, active_depth, &hdr, gi_in, refl_in, glass_view.as_ref(), shad_in, di_in, rc_bg, rc_debug, restir_view.as_ref(), scene.interior_box_gpu(), lts)
                }
            }
            comp.record_direct_routes(
                prop_receivers.get(), car_receivers.get(), people_drawn.get(),
                di.is_some(), refl.is_some(),
                pt.as_ref().and_then(Option::as_ref).is_some_and(|o| o.spec.is_some()),
            );
            // (`--drop-replaced-light`) the old light the composite kept, where a near shader left it out
            if let Some((b, _, frame)) = &bins {
                self.add_old_light(enc, (b, frame), comp, &hdr, active_depth, &draw_bg);
            }
            // Same depth and jitter as the guarded GI pass. All readers of
            // the prior frame have finished, sky and translucency come later.
            if gi.is_some() && lumen_screen.is_some()
                && self.rt_gi.as_ref().is_some_and(rt_gi::RtGi::uses_prior_opaque)
                && let Some(depths) = &self.lumen_depths {
                depths.capture_opaque(enc, &hdr);
            }
            if let Some(m) = samples {
                m.capture(enc, "composite", &hdr);
                if shad.is_some() && self.rt_path_trace.is_none() {
                    comp.sample_sun(enc, m, self.planet.is_some());
                }
                if comp.rc_compact && rc_bg.is_some() && rc_debug == 0 {
                    comp.capture_cache_half(enc, m);
                }
            }
            self.cut_frame(enc, split_finish::at::TRACED);
            city_pass(enc, true, true, CityPart::Rest, lts.map(|(q, b)| (q, b + lighting::Q_CITY_REST)), None, None);
            if city_view && skin_timed && rest_skip == 0 && rest_meas == 0 && let Some(agents) = self.agents.get() {
                agents.sample_player_trace(enc, scene);
            }
            if post_rest_probe {
                city_probe::finish_shot_depth(self, enc, active_depth, rest_skip == 0 && rest_meas == 0);
            }
        } else {
            if let Some(depths) = &self.lumen_depths { depths.invalidate(); }
            // The same terrain cut can straddle trace range. Re-entering at
            // the previous pose must not revive a pre-gap shadow history.
            if self.planet.is_some() && view_scene.is_some() {
                if let Some(shadow) = &self.rt_shadow { shadow.invalidate_region(); }
                if let Some(contact) = &self.rt_contact { contact.restart(); }
            } else if let Some(shadow) = &self.rt_shadow {
                shadow.retire_wind_observation();
            }
            lighting::empty_span(enc, lts, lighting::Q_RT_SHARC, "rt-sharc (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_PRE_VEL, "rt-pre-vel (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_RESTIR_DI, "rt-restir-di (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_GI, "rt-gi (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_REFLECT, "rt-reflect (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_GLASS, "rt-glass (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_SHADOW, "rt-shadow (off)");
            lighting::empty_span(enc, lts, lighting::Q_RESTIR_DI, "restir-di (off)");
            lighting::empty_span(enc, lts, lighting::Q_RT_COMPOSITE, "rt-composite (off)");
            lighting::empty_span(enc, lts, lighting::Q_CITY_REST, "city rest (in the city pass)");
        }
        if city_view && !ug.no_sky_portal && rest_meas & 4 == 0 && rigid_vegetation::foliage_enabled() {
            self.groundcover.encode_grass_feedback(enc, grass_sample.as_ref(), origin);
        }
        frame_order::mark(enc, frame_order::BEFORE_CONTACT);
        if let Some(a) = self.agents.get().filter(|_| city_view) {
            if lab::leaves_out(lab::part::AGENT_CONTACT) {
                a.encode_hero_ssss_active(enc, &self.look, &hdr, active_depth, active_size);
            } else if drs_subrect {
                a.encode_contact_active(enc, &self.look, &hdr, active_depth, active_size); // (`--car-contact`) DRS-clamped
                a.encode_hero_ssss_active(enc, &self.look, &hdr, active_depth, active_size); // (`--npc-hero`) DRS-clamped
            } else {
                a.encode_contact(enc, &self.look, &hdr, active_depth); // (`--car-contact`) the street round the cars, before the water and the occlusion pass
                a.encode_hero_ssss(enc, &self.look, &hdr, active_depth); // (`--npc-hero`) the heroes' separable subsurface blur
            }
        }
        self.cut_frame(enc, split_finish::at::CITY); // (split finish) the city passes finish on a worker
        // the FFT (+ the plain patch cull), the frame copy and the water
        // pass, the city's and the agents' glass drawn over it in the same pass.
        if let Some(w) = water {
            if look::shader_features().drs {
                w.set_active_size(drs_active_size);
            }
            w.encode_compute(enc, occlusion, ts.map(|(q, b)| (q, b + Q_WATER_FFT)));
            let (front, _) = self.probe.front();
            if let Some(target) = backdrop.as_ref() { capture_backdrop(enc, target); }
            // The glass in the same pass, after the water (it tests the read-only depth, never writes it).
            w.encode_draw_with_backdrop(enc, &self.look, &hdr, active_depth, [&self.probe.cube_views[0], &self.probe.cube_views[1]], front, /* hitch2: both cubes */ ts.map(|(q, b)| (q, b + Q_WATER)), ts.map(|(q, b)| (q, b + Q_WATER_PPR)), backdrop.as_ref().filter(|_| drs_active_size.is_none()), |pass| {
                let glass_bg = if use_blend_rt { blend_rt_draw_bg.as_ref().unwrap_or(&draw_bg) } else { &draw_bg };
                pass.set_bind_group(0, glass_bg, &[]);
                self.look.bind_main(pass);
                if use_blend_rt {
                    if let Some(scene) = &self.rt_scene {
                        pass.set_bind_group(2, scene.city_blend_bind_group(), &[]);
                    }
                }
                pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.set_pipeline(active_blend);
                if let Some(g) = &glass_hit {
                    pass.set_bind_group(3, &g.bg, &[]); // (`--glass-reproject`) the panes' mirror-image distances
                }
                if rest_meas & 8 != 0 {
                } else if let Some((g, frame)) = &glass_runs {
                    g.draw(pass, active_blend, frame);
                    glass_runs::submission::draw(self, true, Some(frame), None);
                } else if self.compact {
                    let bound = fb.map(|m| m.city[2]).or_else(|| city_bounds.as_ref().map(|b| b[1]));
                    draw_compacted(pass, bound, self.main_lists.as_ref(), 1, &self.draw_buf, self.object_count as u64 * DRAW_ARGS_BYTES, &self.counter_buf, 4, self.object_count);
                    glass_runs::submission::draw(self, true, None, bound);
                } else if let Some(fr) = &frame_ranges {
                    draw_ranges::draw(pass, &self.draw_buf, self.object_count as u64 * DRAW_ARGS_BYTES, &fr.1); // the glass list's fillable blocks
                } else if self.object_count > self.blend_first {
                    // without the count, the glass list's slots from `blend_first` on (as the city pass draws it)
                    pass.multi_draw_indexed_indirect(&self.draw_buf, self.object_count as u64 * DRAW_ARGS_BYTES, self.object_count - self.blend_first);
                }
                if let Some(a) = self.agents.get().filter(|_| rest_meas & 16 == 0) {
                    a.draw_glass_rt(pass, &self.look, car_rt_bg);
                }
                if let Some(p) = self.props.get() { p.draw_boat_glass(pass, &self.look); }
                if let Some(l) = self.landmarks.get().filter(|_| !wire_overlay && rest_meas & 32 == 0) {
                    // the wire members over the water, with the glass.
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main(pass);
                    l.draw_wires(pass);
                }
                if let Some(l) = far_lights.filter(|_| rest_meas & 64 == 0) {
                    // stage 3, the far lamps after the water.
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main(pass);
                    l.draw(pass, active_depth);
                    if let Some(c) = self.far_cars.get() {
                        c.draw(pass);
                    }
                }
                if fold_wires && rest_meas & 32 == 0 {
                    if let Some(p) = self.props.get() {
                        p.draw_wires_in_pass(pass, &self.look);
                    }
                }
            });
            if let Some(s) = self.surf.get() {
                if drs_subrect {
                    s.encode_active(enc, w, &self.look, &hdr, front, active_size); // DRS-clamped surf strip
                } else {
                    s.encode(enc, w, &self.look, &hdr, front); // the surf strip over the sea, its own depth
                }
            }
        } else if let Some((q, b)) = ts {
            // Every slot a frame resolves is written (empty passes).
            for slot in [Q_WATER_FFT, Q_WATER, Q_WATER_PPR] {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("water off"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + slot), end_of_pass_write_index: Some(b + slot + 1) }),
                });
            }
        }
        if let Some(p) = self.props.get() {
            if !city_view || fold_wires || post_resolve_wires {
                p.empty_wires_ts(enc);
            } else {
                p.draw_wires(enc, color, resolve, active_depth, &self.look); // the overhead wires, a timed pass of their own
            }
        }
        self.cut_frame(enc, split_finish::at::WATER); // (split finish) the water and the wires finish on a worker
        if let Some(m) = samples { m.capture(enc, "scene", &hdr); }
        // (`--ao-chain`) the passes after the filter are known: they take its result where it is
        if ao_chain::wanted() && samples.is_none() && rt.is_some() {
            let feed = self.light_field.as_ref().filter(|_| self.radiance_cache.is_some());
            if !feed.is_some_and(|f| f.records()) && (feed.is_some() || self.rt_contact.is_some()) {
                self.look.request_ao_chain(self.rt_contact.is_some());
            }
        }
        let ao_source = if lab::leaves_out(lab::part::AO) {
            lighting::empty_span(enc, ts, look::Q_AO, "ao (left out)");
            None
        } else {
            self.look.encode_ao_observed(enc, active_depth, &hdr, ts, samples.is_some())
        };
        let ao_layers = samples.and_then(|m| m.begin_ao(enc, self, ao_source?));
        // (`--one-light-cache` bit 64) no feed: the occlusion target keeps the screen's own
        let no_feed = lab::leaves_out(lab::part::LIGHT_FIELD)
            || !one_light_cache::feed_available(one_light_cache::bits(), probes_ready, grid_cells.is_some());
        let mut filled_grids = None;
        if let (Some(f), Some(rc), Some((scene, _, _)), false) = (&self.light_field, &self.radiance_cache, &rt, no_feed) {
            filled_grids = f.encode_active(enc, scene, rc.sample_bind_group(), &self.look, active_depth, &hdr, drs_active_size, lts, grid_cells); // (`--light-field`) the cache into the occlusion target
        } else {
            if let Some(f) = &self.light_field {
                f.skip_evidence();
            }
            lighting::empty_span(enc, lts, lighting::Q_LIGHT_FIELD, "light-field-feed (off)");
        }
        if let Some(a) = &ao_layers { a.after_field(enc); }
        if let (Some(c), Some((scene, _, _)), false) = (&self.rt_contact, &rt, lab::leaves_out(lab::part::CONTACT)) {
            c.encode(enc, scene, &self.look, active_depth); // (`--rt-contact`) the traced near field into the occlusion target
        }
        self.look.finish_ao_chain(enc); // (`--ao-chain`) a pass that did not run after all
        if let Some(a) = ao_layers { a.finish(enc, self); }
        // Staged HDR chain:
        //   sky_resolve -> [taau depth upsample] -> [post-resolve non-history wire overlay]
        //   -> DoF -> Motion Blur -> cine_camera adapt -> sky_bloom (with cam_state sync)
        //   -> [legacy bridge wire overlay when !taa_polish] -> photo_mode -> tone_map + RCAS
        if crate::look::shader_features().glass_reproject {
            self.look.sky.set_glass_reproject(glass_reproject.as_ref().map(|(n, g)| (n, g)), glass_hit.as_ref().map(|g| &g.view));
        }
        let (parity, mfx_job) = self.look.encode_sky_resolve_with(
            enc,
            active_depth,
            &hdr,
            self.agents.get().filter(|_| self.planet.is_none()),
            ts,
            &mut |enc, chain| {
                // (`--lumen-haze`) with the traced scene and the grids this frame filled
                let haze = lumen_haze::launched().then(|| (&self.queue, lumen_haze::source(rt.as_ref().map(|(scene, ..)| *scene), filled_grids)));
                self.lit_fog.encode_with(enc, &self.look, active_depth, chain, lts, haze);
            },
            &mut |pass, all_motion| {
                if self.planet.is_some() { return; }
                if let Some(p) = self.props.get() {
                    p.draw_velocity(pass, &self.look);
                }
                if !all_motion {
                    return;
                }
                if !ug.no_sky_portal {
                    self.groundcover.draw_velocity(pass, &self.look);
                }
                if let Some(w) = water {
                    w.draw_velocity(pass, &self.look, self.probe.front().0);
                }
            },
        );
        if let Some(job) = mfx_job {
            let pass = self.metalfx.get_or_init(|| metalfx::MetalFxPass::new(&self.look.device));
            let params = metalfx::MetalFxParams {
                active_size: job.active_size,
                out_size: job.out_size,
                jitter_ndc: job.jitter_ndc,
                reset: job.reset,
                drs_enabled: job.drs_enabled,
                drs_min_scale: job.drs_min_scale,
            };
            let mfx_ts = lts.map(|(q, b)| (q, b + lighting::Q_METALFX));
            let ok = if let Some(pool) = self.split_finish.get().filter(|p| p.armed()) {
                let mut cbs = Vec::with_capacity(2);
                let ok = pass.encode_buffered(
                    enc,
                    &self.queue,
                    &job.color,
                    active_depth,
                    &job.vel,
                    &job.out,
                    self.look.look_buffer(),
                    &self.look.sky.uniform,
                    params,
                    mfx_ts,
                    &mut cbs,
                );
                pool.push_ready(cbs);
                ok
            } else {
                pass.encode(
                    enc,
                    &self.queue,
                    &job.color,
                    active_depth,
                    &job.vel,
                    &job.out,
                    self.look.look_buffer(),
                    &self.look.sky.uniform,
                    params,
                    mfx_ts,
                )
            };
            if ok {
                self.look.sky.encode_post_metalfx_history(enc, job.parity, &self.look);
            }
        } else {
            lighting::empty_span(enc, lts, lighting::Q_METALFX, "metalfx (off)");
        }
        if let Some(sd) = &scaled_depth {
            self.look.encode_taau_depth_upsample(enc, sd, depth);
        }
        let frustum = *self.last_frustum.lock().unwrap();
        // Non-history native-res HDR view when `post_hdr` is active (`None` on `medium` default -> zero copies).
        let mut cur_hdr = parity.and_then(|_| self.look.sky.post_hdr_view());
        let moving_gold = samples.filter(|m| m.moving_gold_diagnostics());
        // Record actual contributions to the inspected HDR chain. An
        // allocated effect may still decline a particular frame.
        let mut wires_drawn = false;
        let mut cmaa2_applied = false;
        let mut dof_applied = false;
        let mut blur_applied = false;
        if let Some(m) = moving_gold {
            let resolved = self.look.resolved_view();
            m.capture(enc, "post_resolve", cur_hdr.as_ref().or(resolved.as_ref()).unwrap_or(&hdr));
        }
        // Whenever `post_resolve_wires` (`--taa-polish`) OR `cur_hdr` (`t.post_hdr`, which carries
        // `RENDER_ATTACHMENT` and stays separate from `t.hist[parity]`) is active, draw the wire overlay
        // BEFORE DoF & Motion Blur so bridge cables never target non-renderable compute outputs and receive
        // DoF/Motion Blur/Bloom cleanly; on `medium` default (`!wire_before_post`) keep the exact legacy order.
        let wire_before_post = post_resolve_wires || cur_hdr.is_some();
        if wire_before_post {
            let bridge_l = self.landmarks.get().filter(|l| wire_overlay && l.any_overlay_visible(frustum.as_ref()));
            let street_p = self.props.get().filter(|p| post_resolve_wires && p.wires_overlay_ready() && p.wires_pending());
            if let (Some(target), true) = (cur_hdr.as_ref(), bridge_l.is_some() || street_p.is_some()) {
                wires_drawn = true;
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("post-resolve-wires-overlay"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: None,
                        stencil_ops: None,
                    }),
                    timestamp_writes: ts.map(|(q, b)| wgpu::RenderPassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(b + Q_WIRE_OVERLAY),
                        end_of_pass_write_index: Some(b + Q_WIRE_OVERLAY + 1),
                    }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if let Some(l) = bridge_l {
                    pass.set_bind_group(0, &draw_bg, &[]);
                    self.look.bind_main_resolved(&mut pass);
                    l.draw_overlay_visible(&mut pass, frustum.as_ref());
                }
                if let Some(p) = street_p {
                    p.draw_wires_overlay(&mut pass, &self.look);
                }
            } else if let Some((q, b)) = ts {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("post-resolve-wires-overlay (off)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(b + Q_WIRE_OVERLAY),
                        end_of_pass_write_index: Some(b + Q_WIRE_OVERLAY + 1),
                    }),
                });
            }
        }
        // Depth-zero sky has already acquired its atmospheric radiance.
        // Preserve it behind subpixel fibres, before camera and lens effects.
        city_probe::scalp::observe(self, ts, resolved_scalp, enc, cur_hdr.as_ref().unwrap_or(&hdr), depth);
        let resolved_fallback = self.look.resolved_view();
        // Pure-WGSL compute CMAA2 spatial anti-aliasing (after post-resolve wires, before DoF, Motion Blur & bloom).
        if self.look.cmaa2_active() {
            let src = cur_hdr.as_ref().or(resolved_fallback.as_ref()).unwrap_or(&hdr);
            let pass = self.cmaa2.get_or_init(|| cmaa2::Cmaa2Pass::new(&self.look.device));
            if let Some(out) = pass.encode(enc, src, out_size, lts.map(|(q, b)| (q, b + lighting::Q_CMAA2))) {
                cmaa2_applied = true;
                cur_hdr = Some(out);
            }
        } else {
            lighting::empty_span(enc, lts, lighting::Q_CMAA2, "cmaa2 (off)");
        }
        if let Some(m) = moving_gold {
            m.capture(enc, "pre_dof", cur_hdr.as_ref().or(resolved_fallback.as_ref()).unwrap_or(&hdr));
        }
        // Pillar 5 subtle gameplay DoF (after wire overlay & CMAA2, before Motion Blur & bloom).
        if let Some(dof) = &self.dof {
            let src = cur_hdr.as_ref().or(resolved_fallback.as_ref()).unwrap_or(&hdr);
            if let Some(out) = dof.encode(enc, src, depth, &self.look.sky.uniform, out_size, lts) {
                dof_applied = true;
                cur_hdr = Some(out);
            }
        } else {
            lighting::empty_span(enc, lts, lighting::Q_DOF, "dof (off)");
        }
        if let Some(m) = moving_gold {
            m.capture(enc, "pre_motion_blur", cur_hdr.as_ref().or(resolved_fallback.as_ref()).unwrap_or(&hdr));
        }
        // Pillar 5 per-pixel camera + object Motion Blur (after DoF, before `cine_camera` & bloom).
        if let (Some(mb), Some(vel)) = (&self.motion_blur, self.look.sky.velocity_view()) {
            let src = cur_hdr.as_ref().or(resolved_fallback.as_ref()).unwrap_or(&hdr);
            if let Some(out) = mb.encode(enc, src, depth, &vel, self.look.look_buffer(), &self.look.sky.uniform, out_size, lts) {
                blur_applied = true;
                cur_hdr = Some(out);
            }
        } else {
            lighting::empty_span(enc, lts, lighting::Q_MOTION_BLUR, "motion-blur (off)");
        }
        if let Some(m) = moving_gold {
            m.record_post(parity.is_some(), wires_drawn, cmaa2_applied, dof_applied, blur_applied);
            m.capture(enc, "post_motion_blur", cur_hdr.as_ref().or(resolved_fallback.as_ref()).unwrap_or(&hdr));
        }
        // `--cine-camera` exposure adapt BEFORE `sky-bloom` so bloom binding 6 reads fresh `cam_state.gain`.
        self.look.encode_cine_camera(enc, cur_hdr.as_ref(), lts);
        if let Some(m) = samples {
            let resolved = cur_hdr.clone().unwrap_or_else(|| self.look.post_source_view(&hdr));
            m.capture(enc, "resolved", &resolved);
            if let Some(state) = self.look.active_meter_buffer() { m.camera(enc, state); }
        }
        // Bloom reading `cur_hdr` (or `t.hist[parity]` when `cur_hdr` is None) + `cam_state`.
        self.look.encode_sky_bloom(enc, parity, cur_hdr.as_ref(), ts);
        // Legacy bridge wire overlay when `!wire_before_post` (`medium` default path bit-identical).
        if !wire_before_post {
            if let Some(l) = self.landmarks.get().filter(|l| wire_overlay && l.any_overlay_visible(frustum.as_ref())) {
                // the bridges' cables and suspenders over the frame the post reads (after the atmosphere, which wiped them over the sky).
                // Read-only depth attachment (`depth_ops: None`) avoids storing 8 MB of Depth32Float back to DRAM on Metal TBDR.
                let target = cur_hdr
                    .as_ref()
                    .filter(|v| v.texture().usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT))
                    .cloned()
                    .or_else(|| self.look.resolved_view())
                    .unwrap_or_else(|| hdr.clone());
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("landmark-wires-overlay"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
                    timestamp_writes: ts.map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_WIRE_OVERLAY), end_of_pass_write_index: Some(b + Q_WIRE_OVERLAY + 1) }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &draw_bg, &[]);
                self.look.bind_main_resolved(&mut pass);
                l.draw_overlay_visible(&mut pass, frustum.as_ref());
            } else if let Some((q, b)) = ts {
                // the slot is written every frame (an empty pass)
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("landmark-wires-overlay (off)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_WIRE_OVERLAY), end_of_pass_write_index: Some(b + Q_WIRE_OVERLAY + 1) }),
                });
            }
        }
        // (`--scene-light-capture`, CA0; nothing when off) the frame the display pass reads, for the capture's scene-light record.
        if scene_light::enabled() {
            let src = cur_hdr.clone().or_else(|| self.look.resolved_view()).unwrap_or_else(|| hdr.clone());
            scene_light::note_source(src.texture());
        }
        // photo mode (nothing without a photo set): depth of field and its finish over the frame post reads, read by post in its place.
        self.look.set_post_hdr_override(cur_hdr.clone());
        let photo_mode = self.photo_mode.encode(enc, &self.look, depth, &hdr, out_size);
        self.look.encode_post_with_water_src(
            enc,
            output,
            ts,
            water.map(|w| (w, self.probe.front().0)),
            photo_mode.as_ref(),
            cur_hdr.as_ref(),
            true,
        );
        if let Some(votes) = instance_votes { votes.finish(self, enc); }
        for preview in previews {
            preview.encode(self, enc, &self.look.post_source_view(&hdr), out_size, |enc, target, version, timing| {
                let replay = Some((target, version));
                if occlusion {
                    city_pass(enc, false, false, CityPart::All, timing, replay, None);
                }
                city_pass(enc, occlusion, true, CityPart::All, timing.map(|(q, i)| (q, i + if occlusion { 2 } else { 0 })), replay, None);
                occlusion
            });
        }
        self.look.set_post_hdr_override(None);
        if let Some(m) = samples { m.capture(enc, "display", output); }
        if city_view && let Some(c) = &self.city_counts { c.record(enc, &self.counter_buf); }
        if city_view && let Some(g) = &self.glass_runs {
            g.record_coverage(enc, glass_runs.as_ref().map(|(_, frame)| frame), self.cluster_draw.is_some());
        }
        if city_view && let Some(m) = &self.model_lods { m.record(enc); }
        if city_view && let Some(c) = &self.counts {
            let mut bounds = city_bounds;
            if let (Some(b), Some((_, frame))) = (&mut bounds, &glass_runs) {
                b[1] = frame.issued(); // (the calls made; the list may be longer only if some panes had no place)
            }
            let issued = self.main_lists.as_ref().zip(bounds.as_ref().map(|b| b.as_slice()));
            c.encode_copies_with_limits(enc, issued);
        }
        if let Some(vt) = self.cc0.active_vt() {
            if let Some((visible, _)) = &page_requests { visible.tally(enc, &vt.buffer); }
            vt.record(enc);
        }
        if let Some(m) = fb.filter(|m| m.frame > 0) {
            // the bounded lists' counters, read back a frame or two later (never waited for).
            let shadow = self.look.shadow_counter_buffer();
            let probe = self.probe.counter_buffer();
            let serial = (shadow.size() > (look::SHADOW_COUNTER_WORDS * 4) as u64)
                .then(|| self.cluster_draw.as_ref().map(|c| c.stats().submitted_serial)).flatten();
            let mut bounds = self.draw_bounds.lock().unwrap();
            let capture = bounds.capture;
            let mut sources: Vec<(&wgpu::Buffer, u64, u64)> = vec![
                (&self.counter_buf, (COUNTER_WORDS * 4) as u64, FB_CITY),
                (shadow, shadow.size(), FB_SHADOW),
                (probe, probe.size(), capture.offset(FB_PROBE)),
            ];
            if let Some(t) = self.hlod_trees.get() {
                sources.push((t.counter_buffer(), 32, capture.offset(FB_TREES)));
            }
            if let Some(h) = self.hlod.get() {
                sources.push((h.counter_buffer(), 32, capture.offset(FB_HLOD)));
            }
            bounds.feedback.record(enc, m.frame, &sources, (m, serial, submitted_probe));
        }
    }

    /// The counter buffer: see `COUNTER_WORDS`.
    pub fn counter_buffer(&self) -> &wgpu::Buffer {
        &self.counter_buf
    }

    /// Run only the LOD + cull passes for `cam` and read back what they wrote.
    /// For tests and diagnostics; blocks.
    pub fn cull_readback(&self, ctx: &GpuContext, cam: &Camera) -> Result<CullReadback> {
        if self.planet.is_some() {
            return Err(anyhow!("city cull is parked during a regional view"));
        }
        self.update_with(&ctx.queue, cam, UpdatePurpose::CullReadback); // the frustum + LOD reference
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        if let Some(c) = &self.counts {
            c.encode_zero(&mut enc);
        }
        self.encode_bounded_clears(&mut enc);
        self.encode_cull(&mut enc, false, None);
        let draw_bytes = self.draw_buf.size(); // (every list: with the city's classes split, theirs after the late one)
        let cb = (COUNTER_WORDS * 4) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull-readback"),
            size: draw_bytes + cb,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&self.counter_buf, 0, &staging, 0, cb);
        enc.copy_buffer_to_buffer(&self.draw_buf, 0, &staging, cb, draw_bytes);
        pace::submit(&ctx.queue, [enc.finish()]); // counted
        let bytes = read_mapped(ctx, &staging)?;
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        let mut counters = [0u32; COUNTER_WORDS];
        counters.copy_from_slice(&words[..COUNTER_WORDS]);
        let n = self.object_count as usize;
        let (opaque_slots, blend_slots) =
            if self.compact { (counters[0] as usize, counters[1] as usize) } else { (n, n - self.blend_first as usize) };
        let cmds = &words[COUNTER_WORDS..];
        let parse = |from: usize, count: usize| -> Vec<[u32; 5]> {
            cmds[from * 5..(from + count) * 5].chunks_exact(5).map(|c| [c[0], c[1], c[2], c[3], c[4]]).collect()
        };
        let mut draws = parse(0, opaque_slots);
        if let Some(cp) = &self.class_pipelines {
            // (`CityClasses`) the street's, landmarks', and optional special opaque commands after the general class's
            draws.extend(parse(3 * n, counters[CLASS_WORD as usize] as usize));
            draws.extend(parse(5 * n, counters[CLASS_WORD as usize + 2] as usize));
            if cp.special.is_some() {
                draws.extend(parse(7 * n, counters[CLASS_WORD as usize + 4] as usize));
            }
            if cp.glass.is_some() {
                draws.extend(parse(9 * n, counters[CLASS_WORD as usize + 6] as usize));
            }
            if self.volume_classes {
                // (`VolumeClasses`) the general and street objects a volume can reach
                draws.extend(parse(11 * n, counters[NEAR_WORD as usize] as usize));
                draws.extend(parse(13 * n, counters[NEAR_WORD as usize + 2] as usize));
            }
        }
        Ok(CullReadback { counters, draws, blend_draws: parse(n, blend_slots) })
    }

    /// after a submitted frame (`encode`), the counters and every
    /// object index that frame's lists drew (early opaque, late opaque,
    /// transparent; with the count emulation, each list up to the bound it
    /// was drawn with). Compacted lists only. Tests and diagnostics; blocks.
    pub fn drawn_readback(&self, ctx: &GpuContext) -> Result<([u32; COUNTER_WORDS], Vec<u32>)> {
        if !self.compact {
            return Err(anyhow!("drawn_readback needs the compacted lists"));
        }
        let n = self.object_count as u64;
        let cb = (COUNTER_WORDS * 4) as u64;
        let lists = self.draw_buf.size(); // (the city's classes' lists after the late one, when split)
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("drawn-readback"),
            size: cb + lists,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.counter_buf, 0, &staging, 0, cb);
        enc.copy_buffer_to_buffer(&self.draw_buf, 0, &staging, cb, lists);
        pace::submit(&ctx.queue, [enc.finish()]); // counted
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging)?);
        let mut counters = [0u32; COUNTER_WORDS];
        counters.copy_from_slice(&words[..COUNTER_WORDS]);
        let cmds = &words[COUNTER_WORDS..];
        let n = n as usize;
        let mut drawn = vec![];
        let late = if self.occlusion_frame.load(std::sync::atomic::Ordering::Relaxed) { counters[10] as usize } else { 0 };
        let mut lists = vec![(0, counters[0] as usize), (n, counters[1] as usize), (2 * n, late)];
        if let Some(cp) = &self.class_pipelines {
            // (`CityClasses`) the street's, landmarks', and optional special early and late lists
            let late_of = |w: usize| if self.occlusion_frame.load(std::sync::atomic::Ordering::Relaxed) { counters[w] as usize } else { 0 };
            let c = CLASS_WORD as usize;
            lists.extend([(3 * n, counters[c] as usize), (4 * n, late_of(c + 1)), (5 * n, counters[c + 2] as usize), (6 * n, late_of(c + 3))]);
            if cp.special.is_some() {
                lists.extend([(7 * n, counters[c + 4] as usize), (8 * n, late_of(c + 5))]);
            } else if cp.glass.is_some() || self.volume_classes {
                lists.extend([(7 * n, 0), (8 * n, 0)]);
            }
            if cp.glass.is_some() {
                lists.extend([(9 * n, counters[c + 6] as usize), (10 * n, late_of(c + 7))]);
            } else if self.volume_classes {
                lists.extend([(9 * n, 0), (10 * n, 0)]);
            }
            if self.volume_classes {
                // (`VolumeClasses`) the general and street near lists, early and late
                let w = NEAR_WORD as usize;
                lists.extend([(11 * n, counters[w] as usize), (12 * n, late_of(w + 1)), (13 * n, counters[w + 2] as usize), (14 * n, late_of(w + 3))]);
            }
        }
        for (list, (from, count)) in lists.into_iter().enumerate() {
            // (the count emulation) a list draws its slots up to its bound only: past it, nothing was drawn.
            let count = self.main_lists.as_ref().map_or(count, |m| count.min(m.bound(list) as usize));
            drawn.extend(cmds[from * 5..(from + count) * 5].chunks_exact(5).filter(|c| c[1] == 1).map(|c| c[4]));
        }
        Ok((counters, drawn))
    }

    /// Read the LOD groups back (tests).
    pub fn groups_readback(&self, ctx: &GpuContext) -> Result<Vec<GpuLodGroup>> {
        let size = self.group_buf.size();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("groups-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.group_buf, 0, &staging, 0, size);
        pace::submit(&ctx.queue, [enc.finish()]); // counted
        Ok(bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging)?))
    }

    /// the far layer's per-group state as the last LOD pass wrote it (tests).
    pub fn hlod_state_readback(&self, ctx: &GpuContext) -> Result<Vec<u32>> {
        let size = self.hlod_state_buf.size();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("hlod-state-readback"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.hlod_state_buf, 0, &staging, 0, size);
        pace::submit(&ctx.queue, [enc.finish()]);
        Ok(bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging)?))
    }

    /// set the per-cell residency words directly (tests; the far layer's streamer writes them otherwise).
    pub fn write_hlod_flags(&self, queue: &wgpu::Queue, flags: &[u32]) {
        self.note_vis_write();
        self.write_hlod_flags_inner(queue, flags);
    }

    /// Update per-cell residency words from `HlodRuntime`, accounting only for buildings
    /// whose cell transitioned from covered (`!= 0`) to uncovered (`0`) and therefore
    /// return to the city cull lists (`restored_buildings`).
    pub fn write_hlod_flags_delta(&self, queue: &wgpu::Queue, flags: &[u32], restored_buildings: u64) {
        self.note_vis_added(restored_buildings);
        self.write_hlod_flags_inner(queue, flags);
    }

    fn write_hlod_flags_inner(&self, queue: &wgpu::Queue, flags: &[u32]) {
        // a building its far cell covers leaves the sun lists
        if shadow_local::on() {
            self.shadow_write("far-cell flags", true);
        }
        queue.write_buffer(&self.hlod_flags_buf, 0, bytemuck::cast_slice(flags));
        if let Some(r) = &self.ranges {
            r.lock().unwrap().set_hlod_flags(flags); // the kit boxes' rule (draw_ranges)
        }
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().set_hlod_flags(flags);
        }
    }

    /// Read the object table back (tests).
    pub fn objects_readback(&self, ctx: &GpuContext) -> Result<Vec<GpuObject>> {
        let size = self.object_buf.size();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("objects-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.object_buf, 0, &staging, 0, size);
        pace::submit(&ctx.queue, [enc.finish()]); // counted
        Ok(bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging)?))
    }

    /// bytes of a streamed target's buffer (tests: what the upload queue wrote).
    pub fn buffer_readback(&self, ctx: &GpuContext, target: upload::Target, offset: u64, len: u64) -> Result<Vec<u8>> {
        let buf = self.upload_buffer(target).ok_or_else(|| anyhow!("{target:?} has no buffer"))?;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("buffer-readback"), size: len, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, offset, &staging, 0, len);
        pace::submit(&ctx.queue, [enc.finish()]); // counted
        read_mapped(ctx, &staging)
    }

    /// read back a whole texture subresource a streamed write lands
    /// in, rows packed tightly (for the upload test).
    pub fn texture_readback(&self, ctx: &GpuContext, target: upload::Target) -> Result<Vec<u8>> {
        let t = self.upload_texture(target).ok_or_else(|| anyhow!("{target:?} is not an upload texture"))?;
        let row = t.row_bytes();
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64);
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("texture-readback"), size: stride * t.rows() as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: t.texture, mip_level: t.mip, origin: wgpu::Origin3d { x: 0, y: 0, z: t.layer }, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &staging, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride as u32), rows_per_image: Some(t.rows()) } },
            wgpu::Extent3d { width: t.width.next_multiple_of(t.block), height: t.rows() * t.block, depth_or_array_layers: 1 },
        );
        pace::submit(&ctx.queue, [enc.finish()]); // counted
        let padded = read_mapped(ctx, &staging)?;
        Ok(padded.chunks(stride as usize).flat_map(|r| &r[..row as usize]).copied().collect())
    }
}

/// a texture subresource a streamed write lands in: `width` x
/// `height` texels, rows packed tightly in the payload. cc0: a row is a row
/// of `block` x `block` blocks of `texel_bytes` (block 1 for the kit's RGBA8,
/// 4 for BC7 / BC5).
pub struct UploadTexture<'a> {
    pub texture: &'a wgpu::Texture,
    pub mip: u32,
    pub layer: u32,
    pub width: u32,
    pub height: u32,
    /// Bytes of one block (one texel for an uncompressed format).
    pub texel_bytes: u32,
    /// block side in texels.
    pub block: u32,
}

impl<'a> UploadTexture<'a> {
    /// One mip of one layer of `tex` (None: out of range, or a non-square block).
    pub fn of(tex: &'a wgpu::Texture, mip: u32, layer: u32) -> Option<Self> {
        if mip >= tex.mip_level_count() || layer >= tex.depth_or_array_layers() {
            return None;
        }
        let (bw, bh) = tex.format().block_dimensions();
        if bw != bh {
            return None;
        }
        let texel_bytes = tex.format().block_copy_size(None)?;
        Some(Self { texture: tex, mip, layer, width: (tex.width() >> mip).max(1), height: (tex.height() >> mip).max(1), texel_bytes, block: bw })
    }

    /// Bytes of one row of blocks.
    pub fn row_bytes(&self) -> u64 {
        self.width.div_ceil(self.block) as u64 * self.texel_bytes as u64
    }

    /// Rows of blocks.
    pub fn rows(&self) -> u32 {
        self.height.div_ceil(self.block)
    }

    pub fn bytes(&self) -> u64 {
        self.row_bytes() * self.rows() as u64
    }
}

/// Map a MAP_READ buffer, wait, copy out, unmap.
pub fn read_mapped(ctx: &GpuContext, buf: &wgpu::Buffer) -> Result<Vec<u8>> {
    read_mapped_prefix(ctx, buf, buf.size())
}

fn read_mapped_prefix(ctx: &GpuContext, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
    let slice = buf.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("poll: {e}"))?;
    rx.recv()?.map_err(|e| anyhow!("map: {e}"))?;
    let out = slice.get_mapped_range()?.to_vec();
    buf.unmap();
    Ok(out)
}

/// Depth (and optional MSAA colour) targets for a size.
pub struct Targets {
    pub depth: wgpu::TextureView,
    pub msaa: Option<wgpu::TextureView>,
}

impl Targets {
    pub fn new(device: &wgpu::Device, w: u32, h: u32, color_format: wgpu::TextureFormat, sample_count: u32) -> Self {
        let mk = |format, label| {
            // the depth target is read by the pyramid build.
            let usage = if format == DEPTH_FORMAT { wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING } else { wgpu::TextureUsages::RENDER_ATTACHMENT };
            // (`--strand-record-early`) the strand hair is tested against a copy
            let usage = if format == DEPTH_FORMAT && sample_count == 1 && people_strands::copies_depth() { usage | wgpu::TextureUsages::COPY_SRC } else { usage };
            let usage = if format == DEPTH_FORMAT && sample_count == 1 && (w, h) == (1920, 1080)
                && (city_probe::copies() || city_probe::scalp::compares())
                && device.adapter_info().backend == wgpu::Backend::Metal
            {
                usage | wgpu::TextureUsages::COPY_SRC
            } else { usage };
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    // single-sample depth is read by the AO pass;
                    // any depth (MSAA too) is read by the pyramid build.
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Self {
            depth: mk(DEPTH_FORMAT, "depth"),
            // the city renders HDR, so its MSAA target is HDR (color_format is the post's output).
            msaa: (sample_count > 1).then(|| mk(if color_format == look::HDR_FORMAT { color_format } else { look::HDR_FORMAT }, "msaa-color")),
        }
    }
}

#[cfg(test)]
mod rt_park_compat_tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn blend_rt_strips_park_bindings_and_validates_in_naga() {
        let f = look::ShaderFeatures {
            park_materials: true,
            park_margins: true,
            park_aerial_ground: true,
            park_upper_track: true,
            park_upper_wear: true,
            park_turf_fibres: true,
            glass_rt: true,
            rt_shadows: true,
            rt_reflect: true,
            rt_gi: true,
            supermarket: true,
            interior_pbr: true,
            interior_volumes: true,
            station: true,
            uv0_maps: true,
            ..look::ShaderFeatures::ALL
        };
        look::with_shader_features(f, || {
            let raw = look::city_shader_source_blend_rt(&rt_scene::city_blend_trace_wgsl(2));
            assert!(raw.contains("@binding(33)"), "precondition: park_margins present in raw source");
            assert!(raw.contains("@binding(35)"), "precondition: park_aerial present in raw source");
            assert!(!raw.contains("@group(2) @binding(5)"), "city_blend_trace_wgsl must strip duplicate rt_mats");
            let slim = strip_park_bindings_for_blend_rt(raw);
            assert!(!slim.contains("@group(0) @binding(31)"), "stripped blend-rt shader must omit yd_map @binding(31)");
            for b in 33..=36 {
                assert!(!slim.contains(&format!("@binding({b})")), "stripped blend-rt shader must omit @binding({b})");
            }
            assert!(slim.contains("const SF_PARK_MARGINS: bool = false;"));
            assert!(slim.contains("const SF_PARK_AERIAL_GROUND: bool = false;"));
            let module = naga::front::wgsl::parse_str(&slim).unwrap_or_else(|e| panic!("blend-rt parse: {}", e.emit_to_string(&slim)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("blend-rt validate: {e:?}"));
            // Also verify stripping when `yards.wgsl` is active (`--yard-detail` with parcel maps).
            let with_yards = format!("// header\n{}\n// tail\n", crate::wgsl!("yards.wgsl"));
            let stripped_yards = strip_park_bindings_for_blend_rt(with_yards);
            assert!(!stripped_yards.contains("@binding(31)"), "yards.wgsl @binding(31) must be stripped for blend-rt");
            assert!(stripped_yards.contains("fn yd_ground("), "yd_ground stub must replace yards.wgsl");
        });
    }

    #[test]
    fn blend_rt_all_features_stays_within_metal_fragment_buffer_limit() {
        // Real GPU layout verification (Apple Metal caps fragment BuffersAndAccelerationStructures at 29).
        struct ResetRtWanted(bool);
        impl Drop for ResetRtWanted {
            fn drop(&mut self) {
                rt_scene::set_wanted(self.0);
            }
        }
        let _guard = ResetRtWanted(rt_scene::wanted());
        rt_scene::set_wanted(true);
        let f = look::ShaderFeatures {
            rt_gi: true,
            rt_reflect: true,
            glass_rt: true,
            rt_shadows: true,
            supermarket: true,
            interior_pbr: true,
            interior_volumes: true,
            station: true,
            uv0_maps: true,
            hybrid_rooms: true,
            park_margins: true,
            park_aerial_ground: true,
            ..look::ShaderFeatures::ALL
        };
        look::with_shader_features(f, || {
            let Ok(ctx) = GpuContext::new(wgpu::Instance::default(), None, GpuOptions::default()) else {
                return;
            };
            if !ctx.ray_query {
                return;
            }
            let verts = [Vertex { pos: [0.0; 3], normal: 0x0000_7f00, color: 0xffff_ffff }];
            let idx = [0u32, 0, 0];
            let objs = [GpuObject {
                min: [0.0; 3],
                index_count: 3,
                max: [1.0; 3],
                first_index: 0,
                base_vertex: 0,
                kind: scene::ObjectKind::Model as u32,
                copy: 0,
                material: 0,
                lod_group: scene::NO_GROUP,
                lod_role: scene::LOD_ALWAYS,
                far_first_index: 0,
                far_index_count: 0,
            }];
            let renderer = Renderer::from_parts(&ctx, &verts, &idx, &objs, wgpu::TextureFormat::Bgra8UnormSrgb, 1)
                .expect("Renderer::from_parts with ALL features + RT must succeed within Metal's 29-buffer fragment limit");
            assert!(renderer.blend_rt_pipeline.is_some(), "draw-blend-rt pipeline must be built when RT + glass_rt are active");
        });
    }

    #[test]
    fn rt_static_objects_excludes_only_transparent_landmark_glazing() {
        let mut roof_glass_mat = GpuMaterial::vertex_colour();
        roof_glass_mat.flags = authored::F_VERTEX_COLOUR | landmarks::surface_flags(landmarks::SURFACE_PRECAST);
        roof_glass_mat.rough_flatten = -1.0;

        let mut water_mat = GpuMaterial::vertex_colour();
        water_mat.flags = authored::F_VERTEX_COLOUR | landmarks::surface_flags(landmarks::SURFACE_PRECAST);
        water_mat.rough_flatten = -6.0;

        let mut rib_mat = GpuMaterial::vertex_colour();
        rib_mat.flags = authored::F_VERTEX_COLOUR | landmarks::surface_flags(landmarks::SURFACE_PRECAST);
        rib_mat.rough_flatten = -2.0;

        let mut pane_mat = GpuMaterial::vertex_colour();
        pane_mat.flags = authored::F_VERTEX_COLOUR | authored::F_GLASS | authored::F_BLEND;

        let materials = [roof_glass_mat, water_mat, rib_mat, pane_mat];
        let mk = |kind: u32, material: u32| GpuObject {
            min: [0.0; 3],
            first_index: 0,
            max: [1.0; 3],
            index_count: 3,
            base_vertex: 0,
            material,
            lod_group: scene::NO_GROUP,
            lod_role: scene::LOD_ALWAYS,
            kind,
            copy: 0,
            far_first_index: 0,
            far_index_count: 0,
        };
        let objs = [
            mk(scene::ObjectKind::LandmarkNoShadow as u32, 0), // 0: Conservatory roof-glazing -> EXCLUDED
            mk(scene::ObjectKind::LandmarkNoShadow as u32 | scene::BLEND_BIT, 3), // 1: Windmill / Conservatory clear-glazing -> EXCLUDED
            mk(scene::ObjectKind::Landmark as u32, 2), // 2: Conservatory Victorian ribs (`cast: true`) -> KEPT
            mk(scene::ObjectKind::LandmarkNoShadow as u32, 1), // 3: Conservatory lily water (`-6.0`) -> KEPT
            mk(scene::ObjectKind::Model as u32 | scene::BLEND_BIT, 3), // 4: City building glass shell -> KEPT
        ];
        let filtered = rt_static_objects(&objs, &materials);
        assert_eq!(filtered.len(), objs.len(), "array indices must be preserved 1:1");
        assert_eq!(filtered[0].copy, 1, "Conservatory roof-glazing must be excluded from opaque RT shadows");
        assert_eq!(filtered[1].copy, 1, "blended landmark glass-pane must be excluded from opaque RT shadows");
        assert_eq!(filtered[2].copy, 0, "cast:true Conservatory ribs must stay in RT shadows");
        assert_eq!(filtered[3].copy, 0, "opaque LandmarkNoShadow lily water must stay in RT reflections");
        assert_eq!(filtered[4].copy, 0, "hollow city building shells must stay opaque in RT shadows");
    }

    /// The cull's count words hold every class list: the opaque glass's late word (the
    /// last, cull.wgsl `class_word(4, true)`) is inside the array the cull declares, which
    /// is COUNTER_WORDS long (a shorter one had Metal clamp the opaque glass's words into
    /// the special class's late word).
    #[test]
    fn the_cull_counts_every_class_list_in_its_own_word() {
        let last = CLASS_WORD as usize + 2 * 3 + 1;
        assert!(last < COUNTER_WORDS, "the opaque glass's late word {last} is a counter word");
        // (`VolumeClasses`) the general and street classes' near lists after the classes' lists
        assert_eq!(NEAR_WORD as usize, last + 1);
        assert!(NEAR_WORD as usize + 3 < COUNTER_WORDS, "the street's late near word is a counter word");
        assert!(CityClasses::cull_wgsl().contains(&format!("const CC_COUNTER_WORDS: u32 = {COUNTER_WORDS}u;")));
        assert!(crate::wgsl!("cull.wgsl").contains("var<storage, read_write> counters: array<atomic<u32>, CC_COUNTER_WORDS>;"));
    }

    #[test]
    fn pane_transmittance_does_not_enable_alpha_mask_draws() {
        let mut table = authored::MaterialTable::new();
        for code in 1..=15 {
            let mut pane = GpuMaterial::vertex_colour();
            pane.flags = authored::F_TEXTURED | authored::F_GLASS | (code << rooms::PANE_TV_SHIFT);
            table.named(&format!("pane-{code}"), pane);
        }
        let mut hero = GpuMaterial::vertex_colour();
        hero.flags = authored::F_UV0_MAPS;
        table.named("opaque", hero);
        assert!(!table.has_alpha_mask());
        hero.flags |= authored::F_ALPHA_MASK;
        table.named("foliage", hero);
        assert!(table.has_alpha_mask());
    }

    #[test]
    fn alpha_mask_objects_route_exclusively_to_special_class() {
        let mut foliage = GpuMaterial::vertex_colour();
        foliage.flags = authored::F_UV0_MAPS | authored::F_ALPHA_MASK;
        let mut solid_glb = GpuMaterial::vertex_colour();
        solid_glb.flags = authored::F_UV0_MAPS;
        let mut glass_glb = GpuMaterial::vertex_colour();
        glass_glb.flags = authored::F_UV0_MAPS | authored::F_BLEND | authored::F_ALPHA_MASK;
        let materials = [foliage, solid_glb, glass_glb];
        let mk = |kind: u32, material: u32| GpuObject {
            min: [0.0; 3],
            first_index: 0,
            max: [1.0; 3],
            index_count: 3,
            base_vertex: 0,
            material,
            lod_group: scene::NO_GROUP,
            lod_role: scene::LOD_ALWAYS,
            kind,
            copy: 0,
            far_first_index: 0,
            far_index_count: 0,
        };
        let mut objs = [
            mk(scene::ObjectKind::Landmark as u32, 0),
            mk(scene::ObjectKind::Landmark as u32, 1),
            mk(scene::ObjectKind::Landmark as u32 | scene::BLEND_BIT, 2),
        ];
        route_alpha_mask_to_special(&mut objs, &materials);
        assert_eq!(
            objs[0].kind,
            scene::ObjectKind::Landmark as u32 | scene::FITTED_FLOOR_BIT,
            "opaque F_ALPHA_MASK foliage must route to CITY_SPECIAL"
        );
        assert_eq!(
            objs[1].kind,
            scene::ObjectKind::Landmark as u32,
            "solid UV0 GLB must stay in CITY_GENERAL for Early-Z"
        );
        assert_eq!(
            objs[2].kind,
            scene::ObjectKind::Landmark as u32 | scene::BLEND_BIT,
            "blended transparent GLB must stay in transparent pass"
        );
    }
}
