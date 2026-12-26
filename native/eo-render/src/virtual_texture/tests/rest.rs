//! What the draws after the lighting composite do in their fragments.
use super::{p, production_city_features, runtime};
use crate::{agents, look, props};
use wgpu::naga;

/// Per fragment entry: the buffers it writes, whether it can discard, whether it writes depth.
fn facts(label: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    for (i, e) in module.entry_points.iter().enumerate().filter(|(_, e)| e.stage == naga::ShaderStage::Fragment) {
        let uses = info.get_entry_point(i);
        let writes: Vec<_> = module
            .global_variables
            .iter()
            .filter(|(h, v)| v.binding.is_some() && uses[*h].intersects(naga::valid::GlobalUse::WRITE | naga::valid::GlobalUse::ATOMIC))
            .map(|(_, v)| v.name.clone().unwrap_or_default())
            .collect();
        let depth = e.function.result.as_ref().is_some_and(|r| match &module.types[r.ty].inner {
            naga::TypeInner::Struct { members, .. } => members.iter().any(|m| matches!(m.binding, Some(naga::Binding::BuiltIn(naga::BuiltIn::FragDepth)))),
            _ => matches!(r.binding, Some(naga::Binding::BuiltIn(naga::BuiltIn::FragDepth))),
        });
        println!("REST {label} {}: writes {writes:?} discard {} depth {depth}", e.name, uses.may_kill);
    }
}

#[test]
fn rest_draw_facts() {
    let features = production_city_features();
    p::with_mask(p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_MATERIAL_PARALLAX | p::BIT_TAG_MATERIALS, || {
        look::with_shader_features(features, || {
            runtime::with_shared_city_test(|| {
                let far = crate::hlod::HlodOptions::from_env();
                facts("far-layer", &format!("{}\n{}{}", look::city_shader_source_far(), crate::hlod::far_constants_wgsl(&far), crate::hlod::draw_wgsl()));
                facts("far-trees", &crate::hlod_trees::draw_shader_source_with(false, false, true));
                facts("far-trees-late", &crate::hlod_trees::draw_shader_source_with(true, true, true));
                facts("impostors", &crate::tree_impostors::shader_source(false, false));
                facts("props-cutout", &props::prop_draw_source_split(&props::pr_types_src(), false));
                facts("props-opaque", &props::prop_draw_source_split(&props::pr_types_src(), true));
                facts("hybrid-rooms", &crate::hybrid_rooms::draw_source());
                facts("lawn", &crate::lawn_blades::draw_wgsl());
                // (the sward is only drawn with its lawn material in the city shader: its hashes come from there)
                let sward = look::ShaderFeatures { turf_sward: true, nature: features.nature | look::NATURE_TURF, ..features };
                look::with_shader_features(sward, || facts("sward", &crate::lawn_blades::sward::draw_wgsl()));
                facts("farshore", &crate::farshore::shader_source_for_tests());
                facts("decals", include_str!("../../mesh_decals.wgsl"));
                facts("agents", &agents::physical_materials_test_source());
            });
        });
    });
}
