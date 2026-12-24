mod active_split;
mod fixture_draw;
mod fixture_packs;
mod paving;

use super::*;
use crate::{cc0, look, pbr_pipeline as p};

#[test]
fn registration_preserves_material_and_ordinary_sampling() {
    for count in [36, 37, 48, 66, 180] {
        p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
            let mut order = (0..count).map(|i| register(i, count)).collect::<Vec<_>>();
            order.sort_unstable();
            assert_eq!(order, (0..count).collect::<Vec<_>>());
        });
    }
    p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
        let n = cc0::material_layers();
        assert_eq!(cc0::gpu_material_slices(), n - SETS + 1);
        for (kind, id, def) in cc0::all_sets() {
            if kind != eo_assets::cc0::SetKind::Material {
                continue;
            }
            if let Some(i) = index(id) {
                assert_eq!(def.id, PILOT[i]);
            } else {
                assert!((id as usize) < n - SETS);
            }
            if let Some(found) = cc0::layer_of(def.id) {
                assert_eq!(found, id);
            }
        }
        for name in [
            "painted-clapboard",
            "cedar-shingle",
            "brick-buff",
            "brick-common-bond",
        ] {
            let class = cc0::kit_class(name).unwrap();
            assert!(index(cc0::layer_of(class.a).unwrap()).is_some());
        }
        assert!(index(cc0::layer_of("white_stucco").unwrap()).is_none());
        assert!(cc0::kit_class("glass-clear").is_none());
    });
    for mask in [
        0,
        p::PLAY_DEFAULT_MASK,
        p::BIT_TEXTURE_STREAM | p::BIT_VIRTUAL_TEXTURES,
    ] {
        p::with_mask(mask, || {
            assert!(!enabled());
            assert_eq!(cc0::layer_of("WoodSiding009"), Some(1));
            assert!(shader().is_empty());
        });
    }
}

#[test]
fn motion_pressure_rebase_and_reentry_never_relabel_old_pages() {
    let mut c = Residency::new(2);
    let request = |c: &mut Residency, ids: &[usize]| {
        let mut words = vec![0; COUNT + 2];
        for id in ids {
            words[*id] += 1;
        }
        c.observe(&words);
    };
    let a = vt::page_id(0, 0, 0).unwrap();
    let b = vt::page_id(0, 1, 0).unwrap();
    let d = vt::PAGES + vt::page_id(2, 3, 3).unwrap();
    c.table[vt::FINE] = 1;
    request(&mut c, &[a, a, b]);
    assert_eq!(c.wanted.pop(), Some(a));
    let slot = c.admit(a).unwrap();
    c.admit(b).unwrap();
    request(&mut c, &[a, b, d]);
    assert_eq!(c.admit(d), None);
    assert_eq!(c.table[a], slot as u32 + 1);
    c.pending[d] = true;
    c.retire();
    assert!(!c.pending[d] && c.wanted.is_empty());
    assert_eq!(c.admit(d), None);
    request(&mut c, &[b, d]);
    assert_eq!(c.admit(d), Some(slot));
    assert_eq!(c.table[a], 0);
    assert_ne!(c.table[b], 0);
    c.retire();
    request(&mut c, &[a, b]);
    assert_eq!(c.admit(a), Some(slot));
    assert_eq!(c.table[d], 0);
    assert_eq!(c.table[vt::FINE], 1);
    assert_eq!(c.metrics.evictions, 2);
    assert_eq!(c.metrics.stale, 1);
}

fn validate(src: String) {
    use wgpu::naga;
    let module =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let (handle, global) = module
        .global_variables
        .iter()
        .find(|(_, v)| {
            v.binding
                .as_ref()
                .is_some_and(|b| b.group == 0 && b.binding == 21)
        })
        .unwrap();
    let naga::TypeInner::Struct { members, .. } = &module.types[global.ty].inner else {
        panic!("missing material table")
    };
    assert_eq!(members[1].offset as u64, layout().feedback());
    assert_eq!(members[2].offset as u64, layout().bytes());
    for (i, entry) in module.entry_points.iter().enumerate() {
        if entry.stage != naga::ShaderStage::Fragment {
            assert!(info.get_entry_point(i)[handle].is_empty());
        }
    }
    #[cfg(target_os = "macos")]
    {
        use naga::back::msl;
        let opts = msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        msl::write_string(&module, &info, &opts, &msl::PipelineOptions::default()).unwrap();
    }
}

#[test]
fn shared_city_bindings_and_metal_translation() {
    p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
        look::with_shader_features(look::ShaderFeatures::NONE, || {
            validate(look::city_shader_source());
        })
    });
    p::with_mask(
        p::BIT_VIRTUAL_TEXTURES | p::PLAY_DEFAULT_MASK | p::BIT_MATERIAL_PARALLAX,
        || {
            look::with_shader_features(look::ShaderFeatures::ALL, || {
                for class in [
                    look::CITY_GENERAL,
                    look::CITY_STREET,
                    look::CITY_LANDMARK,
                    look::CITY_SPECIAL,
                    look::CITY_GLASS,
                ] {
                    validate(look::city_shader_source_class(class));
                }
                validate(look::city_shader_source_blend());
                validate(look::city_shader_source_probe());
                validate(look::city_shader_source_far());
                validate(look::city_shader_source_wire());
                // ALL leaves ray queries off. Compose the glass path with
                // its actual reflection environment and slim binding layout.
                let glass = look::ShaderFeatures {
                    glass_rt: true,
                    rt_reflect: true,
                    unified_reflect: true,
                    ..look::ShaderFeatures::ALL
                };
                look::with_shader_features(glass, || {
                    let src = look::city_shader_source_blend_rt(
                        &crate::rt_scene::city_blend_trace_wgsl(2),
                    );
                    validate(crate::strip_park_bindings_for_blend_rt(src));
                });
            })
        },
    );
}

#[test]
fn non_city_receivers_keep_their_existing_resource_layout() {
    p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
        let features = look::ShaderFeatures {
            virtual_shadow_maps: true,
            ..look::ShaderFeatures::ALL
        };
        look::with_shader_features(features, || {
            let city = look::city_shader_source();
            assert!(city.contains("vt_materials"));
            assert!(city.contains("fn lk_virtual_page"));
            for shadow in [look::ShadowLevels::Near, look::ShadowLevels::Full] {
                let src = look::city_shader_source_variant_probes(
                    crate::ambient::ShaderLevels::Full, shadow, false,
                );
                assert!(!src.contains("vt_materials"));
                assert!(src.contains("cc0_mats"));
                if cfg!(target_os = "macos") {
                    assert!(!src.contains("fn lk_virtual_page"));
                }
            }
            let props = look::props_city_base_source();
            assert!(!props.contains("vt_materials"));
        });
    });
}


#[test]
fn city_virtual_registration_and_physical_capacity() {
    let mask = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY;
    p::with_mask(mask, || {
        assert!(enabled());
        let l = layout();
        assert_eq!(l.sources.len(), 27);
        assert_eq!(l.slices, 3);
        assert_eq!(l.locked(), 162);
        assert_eq!(l.slots() - l.locked(), 1713);
        for count in [36, 37, 48, 180] {
            let mut order = (0..count).map(|i| register(i, count)).collect::<Vec<_>>();
            order.sort_unstable();
            assert_eq!(order, (0..count).collect::<Vec<_>>());
        }
        let n = cc0::material_layers();
        assert_eq!(cc0::gpu_material_slices(), n - l.sets() + l.slices);
        for (kind, layer, def) in cc0::all_sets() {
            if kind != eo_assets::cc0::SetKind::Material { continue; }
            if let Some(index) = index(layer) {
                assert_eq!(l.sources[index], def.id);
            } else {
                assert!((layer as usize) < n - l.sets());
            }
            if let Some(found) = cc0::layer_of(def.id) {
                assert_eq!(found, layer);
            }
        }
        for name in ["worn_asphalt", "dirty_concrete", "forest_floor",
                     "leafy_grass", "concrete_block_wall", "brick_wall_006"] {
            assert!(index(cc0::layer_of(name).unwrap()).is_some(), "{name}");
        }
        for name in ["white_stucco", "Planks010", "red_bricks_04", "concrete_wall_008",
                     "granite_wall", "blue_metal_plate", "herringbone_pavement",
                     "park_dirt", "gravel_floor_03"] {
            assert!(index(cc0::layer_of(name).unwrap()).is_none(), "{name}");
        }
        look::with_shader_features(look::ShaderFeatures::NONE, || {
            validate(look::city_shader_source());
        });
    });
}

fn complete_scan_catalog() -> Vec<&'static str> {
    let mut catalog: Vec<_> = eo_assets::cc0::MATERIAL_SETS.iter().map(|d| d.id).collect();
    let optional = cc0::TERRAIN_SETS.iter()
        .chain(cc0::SET_A_SETS.iter().map(|(_, d)| d))
        .chain(cc0::STATION_SETS.iter())
        .chain(cc0::GAS_STATION_SETS.iter());
    for d in optional {
        if !catalog.contains(&d.id) {
            catalog.push(d.id);
        }
    }
    catalog
}

#[test]
fn expanded_city_registration_maps_active_scans_and_ordinary_uv4k() {
    let catalog = complete_scan_catalog();
    assert_eq!(catalog.len(), 53);
    let authored: Vec<_> = (0..76).map(|i| format!("uv4k-layer-{i}")).collect();
    for shared in [false, true] {
        let r = CityRegistration::select(
            catalog.clone(), authored.clone(), 5097, shared,
            DeviceLimits::UNBOUNDED, MAX_UPLOAD,
        );
        assert!(r.active);
        assert_eq!(r.shared_active, shared);
        assert!(r.deferred_reason.is_none());
        assert_eq!(r.slices, 4);
        assert_eq!(&r.sources[..CITY.len()], &CITY);
        assert_eq!(r.sources.len(), if shared { catalog.len() } else { 37 });
        let first_virtual = r.remap.len() - r.sources.len();
        let mut permutation = r.remap.clone();
        permutation.sort_unstable();
        assert_eq!(permutation, (0..r.remap.len()).collect::<Vec<_>>());
        for (i, id) in catalog.iter().enumerate() {
            if let Some(source) = r.sources.iter().position(|name| name == id) {
                assert_eq!(r.remap[i], first_virtual + source);
            } else {
                assert!(!shared);
                assert!(r.remap[i] < first_virtual);
            }
        }
        for i in catalog.len()..r.remap.len() {
            assert!(r.remap[i] < first_virtual, "authored UV0 must be ordinary");
        }
        for id in CITY_ONLY_OPTIONAL {
            assert!(r.sources.contains(&id), "{id}");
        }
        for id in ["white_stucco", "park_dirt", "gravel_floor_03", "Rubber004", "Marble012"] {
            assert_eq!(r.sources.contains(&id), shared, "{id}");
        }
        assert!(r.slices * SLOTS - r.sources.len() * vt::PINNED
            >= CITY_LAYOUT.slots() - CITY_LAYOUT.locked());
    }
    // Disabled launch features have no definition in the ordinary registry,
    // including optional scans that also serve a station.
    let mut active: Vec<_> = eo_assets::cc0::MATERIAL_SETS.iter().map(|d| d.id).collect();
    active.push("forest_leaves_04");
    let r = CityRegistration::select(active, vec![], 5100, false, DeviceLimits::UNBOUNDED, MAX_UPLOAD);
    assert_eq!(r.sources.len(), 28);
    assert_eq!(r.sources.last(), Some(&"forest_leaves_04"));
    assert!(!r.sources.contains(&"asphalt_04"));
    assert!(!r.sources.contains(&"plastered_wall_02"));
}

#[test]
fn expanded_city_registration_defers_only_when_capacity_requires() {
    let catalog = complete_scan_catalog();
    let select = |limits, budget| CityRegistration::select(
        catalog.clone(), vec![], 5097, true, limits, budget,
    );
    let city_budget = table_bytes(37) + vt::PAGE_BYTES as u64;
    let r = select(DeviceLimits::UNBOUNDED, city_budget);
    assert!(r.active);
    assert!(!r.shared_active);
    assert_eq!(r.sources.len(), 37);
    assert_eq!(r.deferred_reason, Some("page and table exceed upload budget"));

    let original_budget = CITY_LAYOUT.table() + vt::PAGE_BYTES as u64;
    let r = select(DeviceLimits::UNBOUNDED, original_budget);
    assert!(r.active);
    assert_eq!(r.sources, CITY);
    assert_eq!(r.slices, 3);
    assert!(!r.shared_active);

    let no_page = select(DeviceLimits::UNBOUNDED, original_budget - 1);
    assert!(!no_page.active);
    assert!(!no_page.shared_active);

    // Page-table prefix and existing material records occupy the same
    // storage binding. This limit admits the original city table only.
    let original_binding = CITY_LAYOUT.bytes() + 5097 * cc0::MAT_VEC4 as u64 * 16;
    let limited = DeviceLimits { storage_bytes: original_binding, ..DeviceLimits::UNBOUNDED };
    let r = select(limited, MAX_UPLOAD);
    assert!(r.active);
    assert_eq!(r.sources, CITY);
    assert_eq!(r.deferred_reason, Some("adapter storage buffer size"));

    // Expanding saves array slices even though the page atlas grows.
    let limited = DeviceLimits { array_layers: 4, ..DeviceLimits::UNBOUNDED };
    let r = select(limited, MAX_UPLOAD);
    assert!(r.shared_active);
    assert_eq!(r.remap.len() - r.sources.len() + r.slices, 4);
    assert!(!select(DeviceLimits { array_layers: 3, ..limited }, MAX_UPLOAD).active);
    assert!(!select(DeviceLimits { texture_side: 2048, ..DeviceLimits::UNBOUNDED }, MAX_UPLOAD).active);
}

#[test]
fn shared_city_test_scope_uses_all_base_scans_and_restores_legacy() {
    p::with_mask(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY, || {
        assert!(!shared_city());
        with_shared_city_test(|| {
            assert!(shared_city());
            assert_eq!(layout().sets(), eo_assets::cc0::MATERIAL_SETS.len());
            assert_eq!(layout().slices, 4);
            for def in eo_assets::cc0::MATERIAL_SETS {
                let layer = cc0::layer_of(def.id).unwrap();
                assert_eq!(layout().sources[index(layer).unwrap()], def.id);
            }
        });
        assert!(!shared_city());
        assert_eq!(layout().sets(), 27);
    });
}

#[test]
fn shared_city_vt_fill_respects_other_work_and_configured_limits() {
    let shared = Layout { sources: test_shared_sources(), slices: 4, extra_level: true };
    let fallback = Layout { extra_level: false, ..shared };
    let normal = (1 << 20, 350);
    for layer in [PILOT_LAYOUT, CITY_LAYOUT, fallback] {
        assert_eq!(layer.read_limit(), 24);
        let cache = Residency::for_layout(layer, 64);
        assert_eq!(cache.fill_budget(4 << 20, 2000, true, 24), normal);
    }
    let mut cache = Residency::for_layout(shared, 64);
    assert_eq!(shared.read_limit(), 48);
    assert_eq!(cache.fill_budget(4 << 20, 2000, true, 48), (3 << 20, 1000));
    assert_eq!(cache.fill_budget(2 << 20, 450, true, 48), (2 << 20, 450));
    assert_eq!(cache.fill_budget(1 << 19, 1000, true, 48), (1 << 19, 350));
    assert_eq!(cache.fill_budget(0, 1000, true, 48).0, 0);
    assert_eq!(cache.fill_budget(4 << 20, 0, true, 48), normal);
    assert_eq!(cache.fill_budget(4 << 20, 1000, false, 48), normal);
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, 2), normal);
    cache.epoch = 1;
    cache.last[..64].fill(cache.epoch);
    for i in 0..63 { cache.owners[i] = Some(i); }
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, 48).0,
        shared.table() + vt::PAGE_BYTES as u64);
    cache.owners[63] = Some(63);
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, 48), normal);
}

fn stalled_reader(limit: usize) -> (Worker, mpsc::Receiver<Request>, mpsc::SyncSender<Read>) {
    let (send, jobs) = mpsc::sync_channel(limit);
    let (results, receive) = mpsc::sync_channel(limit);
    let worker = Worker {
        generation: Arc::new(AtomicU64::new(0)),
        send,
        receive,
        front: None,
        retiring: 0,
    };
    (worker, jobs, results)
}

#[test]
fn shared_city_vt_ready_pages_share_bulk_and_stay_charged_across_cuts() {
    let shared = Layout { sources: &["scan"; 50], slices: 4, extra_level: true };
    let table = shared.table();
    let page = vt::PAGE_BYTES as u64;
    let one = table + page;
    let limit = shared.read_limit();
    let (mut worker, jobs, results) = stalled_reader(limit);
    let mut cache = Residency::for_layout(shared, shared.slots() - shared.locked());
    let keys = vec![[3; 32]; shared.sets()];
    let mut outstanding = 0;
    let mut words = vec![0; shared.count() + 2];
    for scan in 0..4 {
        let start = scan * vt::PAGES;
        words[start..start + 1024].fill(1);
    }
    for cut in 1..=4 {
        cache.observe(&words);
        worker.dispatch(&mut cache, &keys, &mut outstanding);
        assert_eq!(outstanding, limit);
        // A full queue with slow I/O must leave all bytes available to bulk.
        assert_eq!(worker.fine_reserve(shared, 4 << 20, outstanding), 0);
        let mut first = None;
        while let Ok(request) = jobs.try_recv() {
            first.get_or_insert(request.id);
            assert!(results.try_send(Read {
                request, data: Some(vec![0; vt::PAGE_BYTES]), us: 1,
            }).is_ok());
        }
        assert_eq!(worker.fine_reserve(shared, one - 1, outstanding), 0);
        for budget in [one, 2 * one - 1, 2 * one, 1 << 20, 4 << 20] {
            let reserve = worker.fine_reserve(shared, budget, outstanding);
            assert!((one..=budget.min(MAX_UPLOAD)).contains(&reserve));
            assert_eq!((reserve - table) % page, 0);
            assert!(reserve <= budget / 2 || reserve == one);
            assert_eq!(worker.front.as_ref().map(|r| r.request.id), first);
            assert_eq!(outstanding, limit);
        }
        // A cut between reservation and publication retires the peeked
        // response together with the rest, even when all 48 have arrived.
        cache.retire();
        worker.retire(cache.generation, &mut outstanding);
        assert_eq!(worker.fine_reserve(shared, 4 << 20, outstanding), 0);
        worker.drain_retired(&mut cache);
        assert_eq!(worker.retiring + outstanding, 0);
        assert_eq!(cache.metrics.stale, cut * limit as u64);
        assert!(worker.take_read().is_none());
    }
}

#[test]
fn shared_city_vt_expired_prefix_cannot_starve_a_moving_view() {
    let layout = Layout { sources: &["scan"; 50], slices: 4, extra_level: true };
    let mut cache = Residency::for_layout(layout, layout.slots() - layout.locked());
    let limit = layout.read_limit();
    let (mut worker, jobs, results) = stalled_reader(limit);
    let keys = vec![[3; 32]; layout.sets()];
    let mut outstanding = 0;
    let mut words = vec![0; layout.count() + 2];
    let mut replies = 0;
    // No cuts. Shift the visible set every eight feedback epochs, with
    // one transfer attempt per two pumps as on expired bulk turns.
    for scan in 0..4 {
        let first = scan * vt::PAGES;
        words.fill(0);
        words[first] = 10000;
        words[first + 64..first + 256].fill(1);
        for view in 1..=8 {
            while let Ok(request) = jobs.try_recv() {
                assert!(results.try_send(Read { request, data: Some(vec![7]), us: 1 }).is_ok());
                replies += 1;
            }
            cache.observe(&words);
            if view % 2 == 0 {
                assert!(worker.fine_reserve(layout, MAX_UPLOAD, outstanding) > 0);
                let (id, _) = worker.take_fine(&mut cache, &keys, &mut outstanding).unwrap();
                cache.admit(id).unwrap();
            }
            worker.dispatch(&mut cache, &keys, &mut outstanding);
            assert_eq!(outstanding, limit);
            assert_eq!(cache.pending.iter().filter(|&&v| v).count(), limit);
            if view == 6 {
                // The previous view expired after four epochs. The current
                // highest-weight request was ready behind it since view 3.
                assert_ne!(cache.table[first], 0, "starved scan {scan}");
            }
        }
    }
    assert!(cache.metrics.stale >= (3 * (limit - 4)) as u64);
    assert_eq!(cache.metrics.reads_us, cache.metrics.stale + 16);
    assert_eq!(replies + jobs.try_iter().count() as u64, cache.metrics.reads_us + outstanding as u64);
    assert_eq!((cache.metrics.failed, cache.metrics.reader_empty), (0, 0));
}

#[test]
fn cut_retry_preserves_the_highest_unsent_request_without_another_view() {
    let mut cache = Residency::for_layout(PILOT_LAYOUT, 2);
    let (worker, jobs, _results) = stalled_reader(1);
    let keys = [[9; 32]; SETS];
    let mut outstanding = 0;
    let mut words = vec![0; COUNT + 2];
    words[0] = 9;
    words[1] = 20;
    cache.observe(&words);
    worker.dispatch(&mut cache, &keys, &mut outstanding);
    assert_eq!(outstanding, 1);
    assert!(!cache.pending[0]);
    assert_eq!(jobs.try_recv().unwrap().id, 1);
    worker.dispatch(&mut cache, &keys, &mut outstanding);
    assert_eq!(jobs.try_recv().unwrap().id, 0);
    assert!(cache.pending[0] && cache.pending[1]);
    assert_eq!(outstanding, 2);
}

#[test]
fn shared_city_vt_overlapping_cuts_keep_one_reader_cap_and_reclaim_cold_slots() {
    let shared = Layout { sources: test_shared_sources(), slices: 4, extra_level: true };
    let mut cache = Residency::for_layout(shared, 64);
    let limit = shared.read_limit();
    let (mut worker, jobs, results) = stalled_reader(limit);
    let keys = vec![[3; 32]; shared.sets()];
    let mut outstanding = 0;
    let mut words = vec![0; shared.count() + 2];
    cache.table[vt::FINE] = 1;
    words[..64].fill(1);
    cache.observe(&words);
    for id in 0..64 { cache.admit(id).unwrap(); }
    let resident = cache.table.clone();

    // The next view can reuse all 64 physical slots. Stall the reader
    // until it holds a full set of requests, then cut twice while it drains.
    let reply = |payload: bool| {
        let request = jobs.try_recv().unwrap();
        let data = payload.then(|| vec![7; vt::PAGE_BYTES]);
        assert!(results.try_send(Read { request, data, us: 0 }).is_ok());
    };
    for (first, released) in [(64, limit), (192, 8), (320, 0)] {
        cache.retire();
        worker.retire(cache.generation, &mut outstanding);
        words.fill(0);
        words[first..first + 128].fill(1);
        cache.observe(&words);
        worker.dispatch(&mut cache, &keys, &mut outstanding);
        if first == 192 {
            assert_eq!(outstanding, 0);
            for n in 0..8 { reply(n == 0); }
            worker.drain_retired(&mut cache);
            worker.dispatch(&mut cache, &keys, &mut outstanding);
        }
        assert_eq!(outstanding, released);
        assert_eq!(outstanding + worker.retiring, limit);
        assert_eq!(cache.pending.iter().filter(|&&p| p).count(), released);
        if released < limit {
            assert_eq!(cache.fill_budget(4 << 20, 1000, true, outstanding).0, MAX_UPLOAD);
        }
    }
    let top = *cache.wanted.last().unwrap();
    for _ in 0..limit { reply(false); }
    worker.drain_retired(&mut cache);
    assert_eq!(cache.metrics.stale, (limit + 8) as u64);
    assert_eq!(cache.metrics.failed, 0);
    assert_eq!(cache.table, resident);
    assert_eq!(worker.retiring, 0);

    // No new GPU feedback. The first request must belong to the last cut.
    worker.dispatch(&mut cache, &keys, &mut outstanding);
    assert_eq!(outstanding, limit);
    let request = jobs.try_recv().unwrap();
    assert_eq!(request.generation, cache.generation);
    assert_eq!(request.id, top);
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, outstanding).0, SHARED_FILL_BYTES);
    let slot = cache.admit(request.id).unwrap();
    assert_eq!(cache.table[request.id], slot as u32 + 1);
    assert_eq!(cache.table[vt::FINE], 1);
    assert_eq!((cache.metrics.evictions, cache.metrics.replacements), (1, 0));
}

#[test]
fn fine_reader_respects_slow_io_expiry_failures_and_cuts() {
    let (mut worker, jobs, results) = stalled_reader(4);
    let mut cache = Residency::for_layout(PILOT_LAYOUT, 4);
    let keys = [[9; 32]; SETS];
    let mut words = vec![0; COUNT + 2];
    let mut outstanding = 0;
    words[..4].copy_from_slice(&[4, 3, 2, 1]);
    cache.observe(&words);
    worker.dispatch(&mut cache, &keys, &mut outstanding);
    let reply = |id: usize, data| {
        let request = jobs.try_recv().unwrap();
        assert_eq!(request.id, id);
        assert!(results.try_send(Read { request, data, us: 2 }).is_ok());
    };
    // The third page is exactly four epochs old when the FIFO recovers.
    words[..2].fill(0);
    cache.observe(&words);
    words[2] = 0;
    for _ in 0..4 { cache.observe(&words); }
    reply(0, Some(vec![0]));
    reply(1, None);
    assert!(worker.take_fine(&mut cache, &keys, &mut outstanding).is_none());
    assert_eq!(outstanding, 2);
    assert_eq!(&cache.pending[..4], &[false, false, true, true]);
    assert_eq!(cache.blocked_until[1], cache.epoch + 120);
    assert_eq!((cache.metrics.stale, cache.metrics.failed, cache.metrics.reader_empty), (1, 1, 1));
    reply(2, Some(vec![2]));
    assert_eq!(worker.take_fine(&mut cache, &keys, &mut outstanding), Some((2, vec![2])));
    assert_eq!(cache.metrics.reads_us, 6);
    reply(3, Some(vec![3]));
    assert!(worker.fine_reserve(PILOT_LAYOUT, MAX_UPLOAD, outstanding) > 0);
    cache.retire();
    worker.retire(cache.generation, &mut outstanding);
    // A replacement request for the same page is now live. Neither its
    // pending bit nor the cancelled reply belongs to this transfer turn.
    cache.observe(&words);
    worker.dispatch(&mut cache, &keys, &mut outstanding);
    assert_eq!((worker.retiring, outstanding), (1, 1));
    assert!(worker.take_fine(&mut cache, &keys, &mut outstanding).is_none());
    assert_eq!((worker.retiring, outstanding), (1, 1));
    worker.drain_retired(&mut cache);
    assert_eq!((worker.retiring, cache.metrics.stale), (0, 2));
    assert!(cache.pending[3]);
    reply(3, Some(vec![4]));
    let changed = [[1; 32]; SETS];
    assert!(worker.take_fine(&mut cache, &changed, &mut outstanding).is_none());
    assert!(!cache.pending[3]);
    assert_eq!((outstanding, cache.metrics.stale), (0, 3));
}

#[test]
fn cut_reader_acknowledges_even_a_request_cancelled_before_io() {
    let pack = vt::unavailable_scan(&eo_assets::cc0::MATERIAL_SETS[0]);
    let request = Request { id: 0, key: pack.key, generation: 0 };
    let worker = Worker::new(vec![pack], 1);
    worker.generation.store(1, Ordering::Release);
    assert!(worker.send.try_send(request).is_ok());
    let receipt = worker.receive.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    assert_eq!((receipt.request.id, receipt.request.generation), (0, 0));
    assert!(receipt.data.is_none());
}

#[test]
fn shared_city_vt_cut_reclaims_only_unneeded_slots_at_fill_rate() {
    let shared = Layout { sources: test_shared_sources(), slices: 4, extra_level: true };
    let mut cache = Residency::for_layout(shared, 64);
    let mut words = vec![0; shared.count() + 2];
    words[..64].fill(1);
    cache.observe(&words);
    for id in 0..64 { cache.admit(id).unwrap(); }
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, 48).0, MAX_UPLOAD);
    cache.retire();
    words[..64].fill(0);
    words[64..128].fill(1);
    cache.observe(&words);
    let (burst, _) = cache.fill_budget(4 << 20, 1000, true, 48);
    assert_eq!(burst, 3 << 20);
    let fill = ((burst - shared.table()) / vt::PAGE_BYTES as u64) as usize;
    assert!(fill > 24);
    for id in 64..64 + fill { cache.admit(id).unwrap(); }
    assert_eq!(cache.metrics.evictions, fill as u64);
    assert_eq!(cache.metrics.replacements, 0);
    // Reactivating all but one old page must bound the next burst.
    words[..64].fill(1);
    let old = cache.owners.iter().flatten().find(|&&id| id < 64).unwrap();
    words[*old] = 0;
    cache.observe(&words);
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, 48).0,
        shared.table() + vt::PAGE_BYTES as u64);
    cache.admit(64 + fill).unwrap();
    assert_eq!(cache.metrics.replacements, 0);
    assert_eq!(cache.fill_budget(4 << 20, 1000, true, 48).0, MAX_UPLOAD);
}

#[test]
fn shared_city_vt_pages_are_distinct_and_fit_the_allocated_mips() {
    let mut pages = std::collections::HashSet::new();
    let layout = Layout { sources: test_shared_sources(), slices: 4, extra_level: true };
    assert_eq!(layout.slots(), 3076);
    assert!(layout.slots() >= complete_scan_catalog().len() * vt::PINNED + 2 * vt::FINE);
    assert_eq!(Layout { extra_level: false, ..layout }.slots(), 2500);
    assert_eq!(CITY_LAYOUT.slots(), 1875);
    assert_eq!(PILOT_LAYOUT.slots(), 625);
    for slot in 0..layout.slots() {
        let (mip, at) = physical_page(slot);
        assert_eq!(mip, u32::from(slot >= 2500));
        assert!(at.z < 4);
        for axis in [at.x, at.y] {
            assert_eq!(axis as usize % vt::PITCH, 0);
            assert!(axis as usize + vt::PITCH <= vt::SIDE >> mip);
        }
        assert!(pages.insert((mip, at.z, at.x, at.y)));
    }
}

#[test]
fn city_virtual_weighted_eviction_and_shared_ancestor() {
    let l = CITY_LAYOUT;
    let mut c = Residency::for_layout(l, 2);
    let a = vt::page_id(0, 16, 16).unwrap();
    let b = vt::PAGES + vt::page_id(0, 4, 4).unwrap();
    let d = 20 * vt::PAGES + vt::page_id(1, 5, 5).unwrap();
    let mut words = vec![0; l.count() + 2];
    words[a] = 100;
    words[b] = 80;
    c.observe(&words);
    let slot = c.admit(a).unwrap();
    c.admit(b).unwrap();

    words[d] = 80;
    c.observe(&words);
    assert_eq!(c.admit(d), None);
    words[d] = 1000;
    c.observe(&words);
    assert!(c.wanted.contains(&d));
    assert!(c.admit(d).is_some());
    assert_eq!(c.table[b], 0);
    assert_eq!(c.table[a], slot as u32 + 1);
    assert_eq!(c.metrics.replacements, 1);

    let mut c = Residency::for_layout(l, 2);
    let child = vt::page_id(0, 0, 0).unwrap();
    let sibling = vt::page_id(0, 1, 0).unwrap();
    let ancestor = parent_page(child).unwrap();
    assert_eq!(parent_page(sibling), Some(ancestor));
    words.fill(0);
    words[child] = 40;
    words[sibling] = 40;
    c.observe(&words);
    assert_eq!(c.weights[ancestor], 80);
    assert_eq!(c.wanted.last(), Some(&ancestor));
    c.admit(ancestor).unwrap();
    c.observe(&words);
    assert_eq!(c.last[ancestor], c.epoch);
    assert_eq!(c.weights[ancestor], 80);
    assert!(c.admit(child).is_some());
    assert!(c.admit(sibling).is_none());
    assert_ne!(c.table[ancestor], 0);
}


#[test]
fn city_virtual_capacity_one_direct_and_fallback_reclaim() {
    let layout = CITY_LAYOUT;
    let child = vt::page_id(0, 0, 0).unwrap();
    let sibling = vt::page_id(0, 1, 0).unwrap();
    let parent = parent_page(child).unwrap();
    let elsewhere = vt::PAGES + child;
    let elsewhere_sibling = vt::PAGES + sibling;
    let elsewhere_parent = parent_page(elsewhere).unwrap();
    let mut words = vec![0; layout.count() + 2];
    let mut c = Residency::for_layout(layout, 1);

    // Equal inherited and direct weight must schedule the actual requested
    // page, even though its coarser ancestor has a larger page ID.
    words[child] = 100;
    c.observe(&words);
    assert_eq!(c.wanted, [child]);
    let request = c.wanted.pop().unwrap();
    let slot = c.admit(request).unwrap();
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.table[child], slot as u32 + 1);

    // A very recent owner remains protected until it is demonstrably cold.
    words.fill(0);
    words[elsewhere] = 1000;
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.admit(elsewhere), None);
    c.observe(&words);
    assert!(c.wanted.is_empty());
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(elsewhere));
    assert_eq!(c.admit(elsewhere), Some(slot));
    assert_eq!(c.table[child], 0);
    c.retire();
    words.fill(0);
    words[child] = 100;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(child));
    assert_eq!(c.admit(child), Some(slot));
    assert_eq!(c.table[elsewhere], 0);

    // A parent gaining independent demand from two leaves may win under
    // pressure. When only one leaf remains, it must reclaim its own parent.
    let mut c = Residency::for_layout(layout, 1);
    words[sibling] = 100;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(parent));
    assert_eq!(c.admit(parent), Some(slot));
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.admit(child), None);
    words[sibling] = 0;
    words[parent] = 1;
    c.observe(&words);
    assert!(c.wanted.is_empty());
    words[parent] = 0;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(child));
    assert_eq!(c.admit(child), Some(slot));
    assert_eq!(c.table[parent], 0);
    assert_eq!(c.metrics.replacements, 1);

    // A shared fallback for another scan stays resident despite an equally
    // weighted child, and an unreadable child cannot be admitted.
    let mut c = Residency::for_layout(layout, 1);
    words.fill(0);
    words[elsewhere] = 200;
    words[elsewhere_sibling] = 200;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(elsewhere_parent));
    assert_eq!(c.admit(elsewhere_parent), Some(slot));
    words[child] = 100;
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.admit(child), None);
    c.retire();
    c.blocked_until[child] = u64::MAX;
    words.fill(0);
    words[child] = 100;
    c.observe(&words);
    assert!(!c.wanted.contains(&child));
    assert_eq!(c.admit(child), None);
    assert_eq!(c.wanted.pop(), Some(parent));
    assert_eq!(c.admit(parent), Some(slot));
    assert_eq!(c.table[elsewhere_parent], 0);
}


#[test]
fn city_virtual_paver_parallax_shader_variants() {
    let base = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX;
    for mask in [base, base | p::BIT_VT_CITY] {
        p::with_mask(mask, || {
            look::with_shader_features(look::ShaderFeatures::ALL, || {
                for class in [look::CITY_GENERAL, look::CITY_STREET] {
                    validate(look::city_shader_source_class(class));
                }
            });
        });
    }
}
