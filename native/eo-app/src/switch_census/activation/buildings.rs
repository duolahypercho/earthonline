//! Options requested before the device and the visible set are known.
//! The renderer still selects classes and ray passes for the current adapter.
use super::{Args, Values, last_switch_in};

pub(super) fn apply(args: &Args, raw: &[String], defaults: bool, values: &mut Values) {
    use eo_render::{CityClasses, CityGlass, VolumeClasses, look, rt_reflect};
    let layers = args.look.aaa_buildings;
    // The model loader opens a finish set only for a loaded house. The
    // distance variants are installed with the furnished reflection set.
    let finished = args.beaver_house && args.house_finishes;
    let furnished = finished && args.house_furniture;
    let photo = furnished && args.house_photo;
    let has = |bit| layers & bit != 0;
    let switch = |name: &str| last_switch_in(raw, name);
    let given = |flag: &str| raw.iter().any(|s| s == flag);
    let facade = |name| switch(name).unwrap_or(defaults);
    let real = eo_render::rooms::real_windows_in(raw);
    let grid = args.look.pane_grid || (real && !given("--no-pane-grid"));
    let classes = !args.bounded_draws && !given(CityClasses::SWITCH);
    let glass = facade("facade-glass")
        || [
            "room-depth",
            "office-floors",
            "lit-rooms",
            "shop-light",
            "window-sunlight",
        ]
        .iter()
        .any(|&name| values.get(name) == Some(&true));
    let volumes = args.look.interior_volumes
        || values.get("subway") == Some(&true)
        || values.get("house-cycles-pbr") == Some(&true)
        || (args.look.interior_pbr && args.supermarket);
    let tunnels = args.structures.is_some_and(|s| s.tunnels);
    let daylight = tunnels && !given("--no-tunnel-portal-sky");
    let physical = switch("physical-portal-sky").unwrap_or_else(|| {
        given("--play") || given("--play-look") || values.get("optics-pbr") == Some(&true)
    });
    let choices = [
        ("house-finishes", finished),
        ("house-patina", finished && args.house_patina),
        ("house-furniture", furnished),
        ("house-photo", photo),
        ("house-photo-lod", photo && args.house_photo_lod),
        ("house-glazing", finished && args.house_glazing),
        ("aaa-buildings", layers & look::AAA_ALL == look::AAA_ALL),
        ("building-clouds", has(look::AAA_CLOUD_REFL)),
        ("skyline-brdf", has(look::AAA_BRDF)),
        ("skyline-bounce", has(look::AAA_BOUNCE)),
        ("skyline-aerial", has(look::AAA_AERIAL)),
        ("skyline-detail", has(look::AAA_DETAIL)),
        ("skyline-field", has(look::AAA_SKYLINE_FIELD)),
        ("night-indigo", has(look::AAA_NIGHT_INDIGO)),
        ("facade-clutter", args.kit && args.facade_clutter > 0),
        ("facade-glass", facade("facade-glass")),
        ("facade-weather", facade("facade-weather")),
        ("facade-patina", facade("facade-patina")),
        ("canyon-glass", facade("canyon-glass")),
        ("drip-grime", facade("drip-grime")),
        ("far-facades", eo_render::facade::far_in(raw)),
        ("far-relief", switch("far-relief") == Some(true)),
        (
            "daylight-highlights",
            switch("daylight-highlights") == Some(true),
        ),
        (
            "enclosed-light",
            switch("enclosed-light").unwrap_or_else(|| eo_render::room_base::requested(raw)),
        ),
        ("city-classes", classes),
        ("city-glass", classes && glass && !given(CityGlass::SWITCH)),
        (
            "volume-classes",
            classes && volumes && args.multiply <= 1 && !given(VolumeClasses::SWITCH),
        ),
        ("pane-grid", grid),
        ("whole-panes", grid && eo_render::whole_panes::asked(raw)),
        ("traced-windows", rt_reflect::traced_windows_at_launch(raw)),
        (
            "adaptive-glass",
            args.look.glass_rt && rt_reflect::adaptive_glass_in(raw),
        ),
        ("tunnels", tunnels),
        ("tunnel-lamps", tunnels && !given("--no-tunnel-lamps")),
        ("tunnel-portal-sky", daylight),
        ("physical-portal-sky", daylight && physical),
        (
            "tunnel-mouth-lighting",
            tunnels && given("--tunnel-mouth-lighting") && !given("--no-tunnel-mouth-lighting"),
        ),
    ];
    values.extend(choices.into_iter().map(|(name, on)| (name.to_owned(), on)));
}
