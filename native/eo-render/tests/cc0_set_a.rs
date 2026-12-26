//! The CC0 set A uses (eo-render cc0.rs `SET_A_*`, one opt-in switch each): off, the arrays,
//! the material table's classes and the shader text are as before; each use alone and all
//! together load their sets at the layers the shaders read, and the city, far-layer, blend and
//! props shaders parse and validate (naga, on the CPU). One test: the switches are process-wide.

use eo_assets::cc0 as ac;
use eo_render::cc0 as rc;

fn validate(name: &str, src: &str) {
    let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
}

fn shaders() -> Vec<(&'static str, String)> {
    vec![
        ("city", eo_render::look::city_shader_source()),
        ("far", eo_render::look::city_shader_source_far()),
        ("blend", eo_render::look::city_shader_source_blend()),
        ("props", eo_render::look::props_city_base_source()),
    ]
}

/// Held by every test that sets the uses or builds a material table: they are process-wide.
pub static SET_A_USES: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn set_a_uses_load_only_their_sets_and_their_shaders_validate() {
    let _one = SET_A_USES.lock().unwrap_or_else(|e| e.into_inner());
    rc::set_set_a(0);
    let base_layers = rc::material_layers();
    let base_sets = rc::all_sets().len();
    let base_text: Vec<String> = shaders().into_iter().map(|(_, s)| s).collect();
    let base_consts = rc::wgsl_constants(0.914);
    eo_render::pbr_pipeline::with_mask(eo_render::pbr_pipeline::BIT_DETAIL_LAYER, || {
        let city = eo_render::look::city_shader_source;
        assert_eq!(city(), eo_render::street_render::with_asphalt_detail(true, city));
    });
    // off: no set A layer, constant, class or shader line
    for (_, d) in rc::SET_A_SETS.iter() {
        assert!(rc::layer_of(d.id).is_none(), "{} loaded with every use off", d.id);
        assert!(!base_consts.contains(&format!("CC0_L_{}", d.id.to_uppercase())), "{}", d.id);
    }
    assert_eq!(rc::kit_class("asphalt-roof").unwrap().a, "tarred_gravel");
    assert!(rc::kit_class("asphalt-roof").unwrap().b.is_none());
    assert!(rc::kit_class("painted-stucco").unwrap().b.is_none());
    assert_eq!(rc::kit_class("interior-smooth-plaster").unwrap().a, "white_stucco");
    assert_eq!(rc::kit_class("painted-white").unwrap().a, "white_stucco");
    for s in &base_text {
        for marker in ["`--roof-bitumen`", "`--stucco-wear`", "`--asphalt-cracks`", "`--leaf-litter`", "`--trail-ground`", "`--room-plaster`"] {
            assert!(!s.contains(marker), "{marker} compiled in with every use off");
        }
    }
    // every set A id is in the provenance manifest (and so verified before it is read)
    let man = ac::Cc0Manifest::get();
    for (_, d) in rc::SET_A_SETS.iter() {
        assert!(man.assets.iter().any(|a| a.id == d.id), "{} not in cc0-manifest.json", d.id);
    }

    // each use alone, then all of them
    let all = rc::SET_A_SWITCHES.iter().fold(0, |m, (_, b)| m | b);
    let cases: Vec<(String, u32)> = rc::SET_A_SWITCHES.iter().map(|(n, b)| (n.to_string(), *b)).chain([("all".to_string(), all)]).collect();
    for (name, bits) in cases {
        rc::set_set_a(bits);
        let loaded: Vec<&str> = rc::SET_A_SETS.iter().filter(|(b, _)| bits & b != 0).map(|(_, d)| d.id).collect();
        assert_eq!(rc::material_layers(), base_layers + loaded.len(), "{name}");
        assert_eq!(rc::all_sets().len(), base_sets + loaded.len(), "{name}");
        let consts = rc::wgsl_constants(0.914);
        for (k, id) in loaded.iter().enumerate() {
            let layer = (base_layers + k) as u32;
            assert_eq!(rc::layer_of(id), Some(layer), "{name}: {id}");
            assert!(rc::all_sets().iter().any(|(kind, l, d)| *kind == ac::SetKind::Material && *l == layer && d.id == *id), "{name}: {id}");
            assert!(consts.contains(&format!("const CC0_L_{}: i32 = {layer};", id.to_uppercase())), "{name}: {id}");
        }
        if bits & rc::SET_A_ROOF_BITUMEN != 0 {
            let c = rc::kit_class("asphalt-roof").unwrap();
            assert_eq!((c.a, c.b, c.drive), ("bitumen", Some("tarred_gravel"), rc::DRIVE_PAINT));
        }
        if bits & rc::SET_A_STUCCO_WEAR != 0 {
            for n in ["painted-stucco", "float-finish-stucco", "scanned-painted-plaster"] {
                let c = rc::kit_class(n).unwrap();
                assert_eq!((c.a, c.b, c.drive), ("white_stucco", Some("plastered_wall_02"), rc::DRIVE_WEAR), "{n}");
            }
        }
        // a room's paint alone takes the scanned wall, and the close grain of other surfaces stays off it
        let room = bits & rc::SET_A_ROOM_PLASTER != 0;
        let c = rc::kit_class("interior-smooth-plaster").unwrap();
        assert_eq!((c.a == "beige_wall_001", c.mode, c.pom_m), (room, rc::MODE_PAINTED, 0.0), "{name}");
        assert_ne!(rc::kit_class("scanned-painted-plaster").unwrap().a, "beige_wall_001", "{name}");
        // painted trim takes the same scan with its own switch, not with the rooms'
        let trim = bits & rc::SET_A_SMOOTH_TRIM != 0;
        let c = rc::kit_class("painted-white").unwrap();
        assert_eq!((c.a == "beige_wall_001", c.mode), (trim, rc::MODE_PAINTED), "{name}");
        let c = rc::kit_class("cast-stone-trim").unwrap();
        assert_eq!((c.a, c.mode), if trim { ("beige_wall_001", rc::MODE_PAINTED) } else { ("concrete_wall_008", rc::MODE_NATURAL) }, "{name}");
        assert_eq!(rc::kit_class("cast-stone").unwrap().a, "concrete_wall_008", "{name}: stone and poured concrete keep theirs");
        eo_render::pbr_pipeline::with_mask(eo_render::pbr_pipeline::BIT_DETAIL_LAYER, || {
            let city = eo_render::look::city_shader_source();
            assert_eq!(city.contains("if (layer == CC0_L_BEIGE_WALL_001) {"), room || trim, "{name}");
            validate(&format!("city with the detail layer ({name})"), &city);
        });
        for (label, src) in shaders() {
            validate(&format!("{label} ({name})"), &src);
        }
        let city = eo_render::look::city_shader_source();
        for (bit, marker) in [
            (rc::SET_A_ROOF_BITUMEN, "`--roof-bitumen`"),
            (rc::SET_A_STUCCO_WEAR, "`--stucco-wear`"),
            (rc::SET_A_ASPHALT_CRACKS, "`--asphalt-cracks`"),
            (rc::SET_A_LEAF_LITTER, "`--leaf-litter`"),
            (rc::SET_A_TRAIL_GROUND, "`--trail-ground`"),
        ] {
            assert_eq!(city.contains(marker), bits & bit != 0, "{name}: {marker}");
        }
        // (eo-render street_render.rs `--no-street-asphalt-4k` off) the carriageway's 4K base and
        // aggregate read `asphalt_04` exactly where `--asphalt-cracks` loads it
        let asphalt = bits & rc::SET_A_ASPHALT_CRACKS != 0;
        assert_eq!(city.contains("cc0_street_asphalt_base(&f"), asphalt, "{name}: the 4K asphalt base");
        assert_eq!(city.contains("g = cc0_street_asphalt_agg(p"), asphalt, "{name}: the 4K aggregate");
        assert_eq!(city.contains("CC0_L_ASPHALT_04, mean, mean_rough, mean_ao)"), asphalt, "{name}: the 4K fresh patches");
        // (`--no-street-scan-cracks` off) the 2K scan's cracks over that base, with it
        assert_eq!(city.contains("st_scan_cracks(&f, p * k, gx * k, gy * k, in.world, mean, mean_rough, mean_ao);"), asphalt, "{name}: the scan's cracks");
        if asphalt {
            // Validate the base and repair calls with the grain lookup compiled,
            // both on a single chart and the near hex path. Detail is independent
            // of the 4K material table and cannot move the scan to another slice.
            if bits == rc::SET_A_ASPHALT_CRACKS {
                use eo_render::pbr_pipeline as pbr;
                let before = (rc::layer_of("asphalt_04"), rc::layer_of("worn_asphalt"), rc::material_layers());
                assert!(before.0.is_some() && before.1.is_some() && before.0 != before.1);
                for mask in [0, pbr::BIT_DETAIL_LAYER, pbr::BIT_DETAIL_LAYER | pbr::BIT_HEX_TILING] {
                    pbr::with_mask(mask, || {
                        let city = eo_render::look::city_shader_source;
                        let old = city();
                        let grain = eo_render::street_render::with_asphalt_detail(true, city);
                        let original = eo_render::street_render::with_asphalt_detail(false, city);
                        validate("4K street asphalt grain", &grain);
                        validate("4K original grain", &original);
                        assert_eq!(original, old);
                        assert_eq!(city(), old);
                        assert_eq!(grain != original, mask & pbr::BIT_DETAIL_LAYER != 0);
                        assert_eq!(before, (rc::layer_of("asphalt_04"), rc::layer_of("worn_asphalt"), rc::material_layers()));
                    });
                }
            }
            // and with TAAU compiled in (`--render-scale` < 1), where their reads take its bias
            let taau = eo_render::look::ShaderFeatures { taau: true, ..eo_render::look::shader_features() };
            let city_taau = eo_render::look::with_shader_features(taau, eo_render::look::city_shader_source);
            assert!(city_taau.contains("fn st_crack_grad_scale() -> f32 {\n    return taau_grad_scale();"), "{name}: the cracks take the TAAU bias");
            assert!(city.contains("fn st_crack_grad_scale() -> f32 {\n    return 1.0;"), "{name}: and none without it");
            validate(&format!("city with TAAU ({name})"), &city_taau);
        }
    }

    // back off: everything as it was, byte for byte
    rc::set_set_a(0);
    assert_eq!(rc::material_layers(), base_layers);
    assert_eq!(rc::wgsl_constants(0.914), base_consts);
    for (s, b) in shaders().into_iter().zip(&base_text) {
        assert!(s.1 == *b, "{} differs after the uses are off again", s.0);
    }
}
