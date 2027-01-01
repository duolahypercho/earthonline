//! Read lens choices through the same feature mask the renderer builds. A
//! switch for a single layer has no effect with the camera pass disabled.
use super::{Args, Values, last_switch_in};
use eo_render::{cine_post, look};

pub(super) fn apply(args: &Args, raw: &[String], values: &mut Values) {
    let features = look::ShaderFeatures::of(&args.look, false, false, false);
    let has = |mask| features.camera_bits & mask != 0;
    for (on, _, mask) in crate::play::CAMERA_LAYERS {
        values.insert(on[2..].to_owned(), has(*mask));
    }
    let low = crate::low_camera_choice(raw).unwrap_or(true);
    let camera = look::CameraSwitches::from_args(raw.iter().cloned());
    let date = eo_look::season::SkyDateFeatures::from_args(raw);
    let given = |flag: &str| raw.iter().any(|s| s == flag);
    let settings = [
        ("low-camera", low),
        ("default-camera", !low),
        ("camera-chroma", has(cine_post::CAM_BIT_CHROMA)),
        ("daylight-shoulder", has(cine_post::CAM_BIT_DAYLIGHT_SHOULDER)),
        ("shade-exposure", has(cine_post::CAM_BIT_SHADE_EXPOSURE)),
        ("anamorphic-lens", has(cine_post::CAM_BIT_ANAMORPHIC)),
        ("lens-streaks", features.anamorphic && has(cine_post::CAM_BIT_FLARE)
            && last_switch_in(raw, "lens-streaks") == Some(true)),
        ("camera-curve", eo_render::camera_curve::in_args(raw)),
        ("camera-colour", eo_render::camera_colour::in_args(raw)),
        ("one-camera", eo_render::one_camera::in_args(raw)),
        ("post-mrt", last_switch_in(raw, "post-mrt") == Some(true)),
        ("gg2-camera", !given("--no-gg2-camera")),
        ("camera-look", camera.look),
        ("scene-meter", camera.meter),
        ("lamp-photocell", camera.photocell),
        ("gg3-sky", !given("--no-gg3-sky") && !given("--no-gg3")),
        ("photo-season", date.photo_season),
        ("cirrus2", date.cirrus2),
        ("sky-day-fade", date.sky_day_fade),
        ("live-calendar", date.live_calendar),
        ("dolores-optics", look::dolores_optics_in_args(raw)),
        ("optics-pbr", eo_render::optics_pbr::last_given(raw).unwrap_or(false)),
        ("tunnel-portal-exposure", given("--tunnel-portal-exposure") && !given("--no-tunnel-portal-exposure")),
    ];
    values.extend(settings.into_iter().map(|(name, on)| (name.to_owned(), on)));
}
