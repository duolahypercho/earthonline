//! Switches consumed before the first roof, ground or yard is built.
//! The title, play and capture parsers accept the same spellings.
pub(crate) mod parking;
pub(crate) mod street;

use eo_data::roof_colours;
use eo_kit::wall_paint;
use eo_props::{lidar_trees, yards};
use eo_render::ground2;

pub(crate) const SWITCHES: &[&str] = &[
    "--no-roof-colours", "--no-roof-contrast", "--no-roof-parapet", "--no-roof-patches",
    "--no-roof-plant", "--no-wall-paint", "--no-ground-green", "--no-ground-hills",
    "--no-ground-contact", "--yard-lidar-trees", "--no-yard-lidar-trees", "--no-yard-plants",
    "--no-yard-objects", "--no-yard-stairs", "--no-yard-wood",
];

pub(crate) fn apply(raw: &[String]) {
    let has = |flag: &str| raw.iter().any(|arg| arg == flag);
    roof_colours::set_enabled(!has("--no-roof-colours"));
    roof_colours::set_feature("contrast", !has("--no-roof-contrast"));
    roof_colours::set_feature("parapet", !has("--no-roof-parapet"));
    roof_colours::set_feature("patches", !has("--no-roof-patches"));
    roof_colours::set_feature("plant", !has("--no-roof-plant"));
    wall_paint::set_enabled(!has("--no-wall-paint"));
    ground2::set_on("green", !has("--no-ground-green"));
    ground2::set_on("hills", !has("--no-ground-hills"));
    ground2::set_on("contact", !has("--no-ground-contact"));
    lidar_trees::set_enabled(has("--yard-lidar-trees") && !has("--no-yard-lidar-trees"));
    yards::set_plants_enabled(!has("--no-yard-plants"));
    yards::set_items_enabled(!has("--no-yard-objects"));
    yards::set_backs_enabled(!has("--no-yard-stairs"));
    yards::set_wood_enabled(!has("--no-yard-wood"));
}

pub(crate) fn values() -> [(&'static str, bool); 14] {
    [
        ("roof-colours", roof_colours::enabled()),
        ("roof-contrast", roof_colours::feature_on("contrast")),
        ("roof-parapet", roof_colours::feature_on("parapet")),
        ("roof-patches", roof_colours::feature_on("patches")),
        ("roof-plant", roof_colours::feature_on("plant")),
        ("wall-paint", wall_paint::enabled()),
        ("ground-green", ground2::on("green")),
        ("ground-hills", ground2::on("hills")),
        ("ground-contact", ground2::on("contact")),
        ("yard-lidar-trees", lidar_trees::enabled()),
        ("yard-plants", yards::plants_enabled()),
        ("yard-objects", yards::items_enabled()),
        ("yard-stairs", yards::backs_enabled()),
        ("yard-wood", yards::wood_enabled()),
    ]
}
