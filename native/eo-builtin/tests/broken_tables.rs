//! A broken data file in a checkout does not stop the game: its reader takes the copy built into
//! the binary. One test, in a process of its own: a table is read once per process.
use eo_data::material_live::LiveRecords;
use eo_data::material_record::{Value, shared};
use eo_data::tables::{Origin, builtin, report, stand_in};

fn edited(path: &str, from: &str, to: &str) -> &'static str {
    let good = builtin(path).unwrap();
    assert!(good.contains(from), "{path}: {from}");
    good.replacen(from, to, 1).leak()
}

#[test]
fn a_broken_table_leaves_the_built_in_copy() {
    eo_builtin::install();
    // cut off in the middle of a save
    let cars = "eo-player/data/vehicles.json";
    stand_in(cars, &builtin(cars).unwrap()[..2000]);
    // a value named wrongly
    let settings = "eo-assets/data/settings.json";
    stand_in(settings, edited(settings, "\"wear\"", "\"waer\""));
    // whole, and a shared value the car finishes cannot carry (the GPU row holds two decimals)
    let materials = "eo-assets/data/materials.json";
    stand_in(materials, edited(materials, "\"roughness\": 0.06", "\"roughness\": 0.065"));
    assert_eq!(shared().unwrap().get("glass/clear").unwrap().param("roughness").unwrap().value, Value::Number(0.065));

    let sedan = eo_player::vehicle::settings::of(eo_player::vehicle::settings::Car::Sedan);
    assert!(sedan.curb_lb > 2000.0 && sedan.gears.len() > 3, "{sedan:?}");
    assert!(eo_agents::automotive::records::current().catalog.len() > 160);
    assert_eq!(shared().unwrap().get("glass/clear").unwrap().param("roughness").unwrap().value, Value::Number(0.06), "the copy, for every reader");

    let mut store = LiveRecords::default();
    store.add_settings().unwrap();
    eo_agents::automotive::records::join_live(&mut store).unwrap();
    let origin = |path: &str| report().into_iter().find(|r| r.path == path).unwrap().origin;
    assert_eq!([cars, settings].map(origin), [Origin::BuiltIn; 2]);
    assert_eq!(origin("eo-agents/data/car-finishes.json"), Origin::Checkout, "the finishes were not at fault");
}
