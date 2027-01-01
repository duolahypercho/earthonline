//! These render options read the last explicit form of their own switch.
//! A launch choice describes configuration. The live survey reports device,
//! pipeline and scene eligibility separately.
const PAIRS: &[[&str; 2]] = &[
    eo_render::ao_chain::SWITCHES,
    eo_render::city_bins::old_light::SWITCHES,
    eo_render::fence_boards::SWITCHES,
    eo_render::lamp_maps_rest::SWITCHES,
    eo_render::light_field::HISTORY_SWITCHES,
    eo_render::pipeline_threads::ARCHIVE_SWITCHES,
    eo_render::pipeline_threads::LOOP_SWITCHES,
    eo_render::pipeline_threads::RAY_STRUCTURE_SWITCHES,
    eo_render::rest_order::SWITCHES,
    eo_render::settled_uniforms::SWITCHES,
    eo_render::shadow_bounds::SWITCHES,
    ["--cladding-finish", "--no-cladding-finish"],
    ["--cluster-view", "--no-cluster-view"],
    ["--keep-sun-pages", "--no-keep-sun-pages"],
    ["--light-samples", "--no-light-samples"],
    ["--probe-aim-rays", "--no-probe-aim-rays"],
    ["--stable-shadows", "--no-stable-shadows"],
    ["--surface-lighting", "--no-surface-lighting"],
    eo_render::agents::PEOPLE_RECEIVER_SWITCHES,
    eo_render::agents::depth_first::SWITCHES,
    eo_render::bounce_by_ray::SWITCHES,
    eo_render::city_bins::SWITCHES,
    eo_render::city_bins::surfaces::SWITCHES,
    eo_render::city_counts::SWITCHES,
    eo_render::city_solid::SWITCHES,
    eo_render::class_turns::SWITCHES,
    eo_render::drawn_ground::SWITCHES,
    eo_render::even_classes::SWITCHES,
    eo_render::facade_sun::SWITCHES,
    eo_render::far_shade_by_ray::SWITCHES,
    eo_render::foot_dirt::SWITCHES,
    eo_render::frame_order::SWITCHES,
    eo_render::front_fit::SWITCHES,
    eo_render::front_yard::PLAIN_SWITCHES,
    eo_render::frontage_walk_tone::SWITCHES,
    eo_render::furnished_rooms::SWITCHES,
    eo_render::glass_runs::SWITCHES,
    eo_render::hex_skip::SWITCHES,
    eo_render::icb_draws::SWITCHES,
    eo_render::kit::SHARED_ROOM_SWITCHES,
    eo_render::kit_weld::SWITCHES,
    eo_render::lamp_kinds::SWITCHES,
    eo_render::light_by_cause::SWITCHES,
    eo_render::light_field::COVERAGE_SWITCHES,
    eo_render::light_field::PHASE_SWITCHES,
    eo_render::light_field::POSED_SWITCHES,
    eo_render::light_field::RECEIVER_SWITCHES,
    eo_render::light_shadow::LAMP_PROP_CAPACITY_SWITCHES,
    eo_render::lumen_haze::SWITCHES,
    eo_render::one_exposure_meter::SWITCHES,
    eo_render::one_joint::SWITCHES,
    eo_render::one_light_cache::SWITCHES,
    eo_render::own_detail::SWITCHES,
    eo_render::pane_weather::SWITCHES,
    eo_render::people_hero::HERO_LIGHT_FIELD_RECEIVER_SWITCHES,
    eo_render::people_hero::bounce_light::EVEN,
    eo_render::people_hero::bounce_light::SWITCHES,
    eo_render::people_hero::station_lamps::SWITCHES,
    eo_render::people_strands::CORE_SKIP_SWITCHES,
    eo_render::people_strands::RECORD_EARLY_SWITCHES,
    eo_render::people_strands::SPREAD_SWITCHES,
    eo_render::people_strands::STACKS_SWITCHES,
    eo_render::probe_handover::SWITCHES,
    eo_render::probe_rest::SWITCHES,
    eo_render::quiet_probe_faces::SWITCHES,
    eo_render::radiance_cache::LOCAL_LIGHT_SWITCHES,
    eo_render::radiance_cache::MOTION_REFRESH_SWITCHES,
    eo_render::rays_leave_stand_ins::SWITCHES,
    eo_render::receivers_first::SWITCHES,
    eo_render::reflected_city::SWITCHES,
    eo_render::restir_di::FINAL_VISIBILITY_SWITCHES,
    eo_render::restir_di::ORDERED_PROPOSAL_SWITCHES,
    eo_render::restir_di::SPLIT_DIRECT_SWITCHES,
    eo_render::restir_di::penumbra::HISTORY_SWITCHES,
    eo_render::restir_di::penumbra::PICK_SWITCHES,
    eo_render::restir_di::penumbra::TUBE_SWITCHES,
    eo_render::room_glass::SWITCHES,
    eo_render::rooms_reflect_rooms::SWITCHES,
    eo_render::rt_gi::FALLBACK_LIST_SWITCHES,
    eo_render::rt_gi::ISOLATED_SWITCHES,
    eo_render::rt_gi::LUMEN_LITE_SWITCHES,
    eo_render::rt_gi::LUMEN_RESTIR_GATHER_SWITCHES,
    eo_render::rt_gi::LIST_ONCE_SWITCHES,
    eo_render::rt_gi::MOTION_GUARD_SWITCHES,
    eo_render::rt_gi::PROBE_CULL_SWITCHES,
    eo_render::rt_gi::PROBE_DIRECTION_JITTER_SWITCHES,
    eo_render::rt_gi::PROBE_DIRECTION_R2_SWITCHES,
    eo_render::rt_gi::PROBE_SHARE_SWITCHES,
    eo_render::rt_gi::PROBE_SPATIAL_FILTER_SWITCHES,
    eo_render::rt_reflect::HEMISPHERE_SWITCHES,
    eo_render::rt_scene::lamp_table::SWITCHES,
    eo_render::rt_scene::query_device::SWITCHES,
    eo_render::rt_scene::query_device::SOFTWARE,
    eo_render::rt_scene::local::SWITCHES,
    eo_render::rt_scene::moved::SWITCHES,
    eo_render::rt_scene::room::SWITCHES,
    eo_render::rt_waves::SWITCHES,
    eo_render::sealed_rooms::SWITCHES,
    eo_render::seamless_detail::SWITCHES,
    eo_render::shadow_merge::SWITCHES,
    eo_render::sill_runs::SWITCHES,
    eo_render::small_tiles::SWITCHES,
    eo_render::storey_lamps::SWITCHES,
    eo_render::thin_edges::SWITCHES,
    eo_render::tower_glass::SWITCHES,
    eo_render::trim_on_masonry::SWITCHES,
    eo_render::virtual_texture::resolved::SWITCHES,
    eo_render::virtual_texture::visible::SWITCHES,
    eo_render::water::near_fine::SWITCHES,
    eo_render::window_joinery::SWITCHES,
    eo_render::window_openings::OPEN_SWITCHES,
    eo_render::window_openings::SCREEN_SWITCHES,
    eo_render::window_view::SWITCHES,
    crate::startup::TILE_RELEASE_SWITCHES,
    ["--wall-condition", "--no-wall-condition"],
    ["--posed-page-cull", "--no-posed-page-cull"],
    ["--local-shadow-updates", "--no-local-shadow-updates"],
    ["--reflect-read-only", "--no-reflect-read-only"],
    ["--gi-visibility", "--no-gi-visibility"],
];

fn pairs() -> impl Iterator<Item = &'static [&'static str; 2]> {
    PAIRS.iter()
        .chain(eo_render::early_tests::SWITCHES.as_chunks::<2>().0)
        .chain(eo_render::pipeline_threads::COMMAND_BUFFER_SWITCHES.as_chunks::<2>().0)
        .chain(eo_render::rt_match::SWITCHES.as_chunks::<2>().0)
        // The last two pane controls and ray structure ordering have their own defaults.
        .chain(eo_render::pane_mirror::SWITCHES.as_chunks::<2>().0.iter().take(4))
        .chain(eo_render::rt_scene::refit::SWITCHES.as_chunks::<2>().0.iter().filter(|p| p[0] != "--order-ray-structures"))
}

pub(super) fn options(raw: &[String]) -> impl Iterator<Item = (String, bool)> + '_ {
    pairs().map(|&[on, off]| (on[2..].to_owned(), eo_render::facade::last_switch(raw, on, off)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_options_follow_both_orders_in_a_fresh_process() {
        // Some renderer choices bind std::env::args() on their first read.
        // Run the real getters in a child with precisely the line being checked.
        const ENV: &str = "EO_TEST_RENDERER_PROFILE";
        let Ok(order) = std::env::var(ENV) else {
            for order in ["on", "off"] {
                let name = concat!(module_path!(), "::renderer_options_follow_both_orders_in_a_fresh_process");
                let name = name.split_once("::").unwrap().1;
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.env(ENV, order).args(["--exact", name, "--test-threads=1", "--", "--play", "--no-measured-defaults"]);
                for &[on, off] in pairs() {
                    cmd.args(if order == "on" { [off, on] } else { [on, off] });
                }
                if order == "off" {
                    cmd.args(crate::flags::RENDERER_KILLS).args(["--no-probe", "--no-probe-defer", "--no-atlas2"]);
                }
                let output = cmd.output().unwrap();
                let out = String::from_utf8_lossy(&output.stdout);
                assert!(output.status.success() && out.contains("1 passed; 0 failed"),
                    "{order}: {out} {}", String::from_utf8_lossy(&output.stderr));
            }
            return;
        };
        let line: Vec<_> = std::env::args().skip_while(|a| a != "--play").collect();
        let launch = super::super::profile(&line).unwrap();
        let row = &launch["resolved"];
        for &kill in crate::flags::RENDERER_KILLS {
            assert_eq!(row[&kill[5..]], order == "on", "{kill}");
        }
        for key in ["probe", "probe-defer", "atlas2"] {
            assert_eq!(row[key], order == "on", "{key}");
        }
        assert_eq!(eo_render::alloc::VmBlocks::on(), cfg!(target_os = "macos") && order == "on");
        for &[on, _] in pairs() {
            assert_eq!(row[&on[2..]], order == "on", "{on} {order}");
        }
        for (key, actual) in [
            ("ray-query-preview", eo_render::rt_scene::query_device::preview()),
            ("software-rays-only", eo_render::rt_scene::query_device::software_only()),
            ("fast-ray-structures", eo_render::pipeline_threads::fast_ray_structures()),
            ("trusted-loops", eo_render::pipeline_threads::trusted_loops()),
            ("rest-far-last", eo_render::rest_order::on()),
            ("fence-boards-vary", eo_render::fence_boards::on()),
            ("shadow-draw-bounds", eo_render::shadow_bounds::asked()),
            ("keep-sun-pages", eo_render::shadow_bounds::keep::asked()),
            ("motion-bounds", eo_render::counted::MotionBounds::wanted()),
            ("cut-window", eo_render::counted::CutWindow::wanted()),
            ("turn-memory", eo_render::counted::TurnMemory::wanted()),
            ("overflow-window", eo_render::counted::OverflowWindow::wanted()),
            ("recovery-cascades", eo_render::look::RecoveryCascades::wanted()),
            ("probe-face-counts", eo_render::probe::ProbeFaceCounts::wanted()),
            ("lamp-spread", eo_render::sky::lamp_spread_enabled()),
            ("far-street-light", eo_render::sky::far_street_light_enabled()),
            ("tower-glass", eo_render::tower_glass::at_start()),
            ("wall-condition", eo_kit::condition::enabled()),
            ("posed-page-cull", eo_render::props_page_cull::asked()),
            ("local-shadow-updates", eo_render::shadow_local::asked()),
            ("reflect-read-only", eo_render::reflect_read_only::asked()),
            ("rt-scene-match", eo_render::rt_match::last_given(&line).unwrap_or(false)),
            ("pane-leaves", eo_render::pane_mirror::leaves_requested(&line)),
            ("city-bins", eo_render::city_bins::on()),
            ("city-counts", eo_render::city_counts::on()),
            ("city-depth-first", eo_render::city_solid::on()),
            ("far-shade-by-ray", eo_render::far_shade_by_ray::on()),
            ("frontage-walk-tone", eo_render::frontage_walk_tone::on()),
            ("glass-by-material", eo_render::glass_runs::on()),
            ("hex-weight-skip", eo_render::hex_skip::asked()),
            ("lamp-kinds", eo_render::lamp_kinds::on()),
            ("one-foot-dirt", eo_render::foot_dirt::on()),
            ("one-joint-pattern", eo_render::one_joint::asked()),
            ("own-detail", eo_render::own_detail::on()),
            ("pane-weather", eo_render::pane_weather::on()),
            ("probe-class-turns", eo_render::class_turns::asked()),
            ("probe-even-classes", eo_render::even_classes::asked()),
            ("probe-handover", eo_render::probe_handover::on()),
            ("probe-share-rest", eo_render::probe_rest::on()),
            ("quiet-probe-faces", eo_render::quiet_probe_faces::on()),
            ("rays-leave-stand-ins", eo_render::rays_leave_stand_ins::on()),
            ("receivers-first", eo_render::receivers_first::on()),
            ("reflected-city", eo_render::reflected_city::on()),
            ("room-glass", eo_render::room_glass::on()),
            ("runs-from-sills", eo_render::sill_runs::on()),
            ("sealed-rooms", eo_render::sealed_rooms::on()),
            ("seamless-detail", eo_render::seamless_detail::on()),
            ("thin-edges-keep-light", eo_render::thin_edges::on()),
            ("trim-on-masonry", eo_render::trim_on_masonry::on()),
            ("vt-resolved-table", eo_render::virtual_texture::resolved::on()),
            ("weld-kit-vertices", eo_render::kit_weld::enabled()),
            ("window-joinery", eo_render::window_joinery::on()),
            ("window-view", eo_render::window_view::on()),
        ] {
            assert_eq!(row[key], actual, "{key} {order}");
        }
    }
}
