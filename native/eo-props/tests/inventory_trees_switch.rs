//! `--inventory-trees` through its own switch (eo-props `inventory_trees::set_enabled`, set by
//! eo-app `load_world`): on, `JsProps::load` gives the exported list with `append`'s rows after
//! it; set back off, the exported list value for value. A binary of its own, one test: the
//! switch is process-wide, and the integration tests load the list with it off.
//!
//!   cargo test --release -p eo-props --test inventory_trees_switch -- --nocapture

use eo_props::inventory_trees::{append, enabled, set_enabled};

#[test]
fn inventory_trees_switch_appends_and_restores_the_list() {
    assert_eq!(eo_data::groundscale::scale(), 1.0, "the list compared as packed");
    assert!(!enabled(), "off by default");
    let export = eo_props::JsProps::from_gz(eo_props::data::PROPS_JS_GZ).unwrap().trees;
    let off = eo_props::JsProps::load().unwrap().trees;
    assert_eq!((&off.data, off.exported), (&export.data, None), "off: the list as exported");
    let table = eo_data::tree_sizes::TreeSizes::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let mut want = export.clone();
    let a = append(&mut want, &table);
    assert!(a.appended > 0);
    set_enabled(true);
    let on = eo_props::JsProps::load().unwrap().trees;
    set_enabled(false);
    assert_eq!(on.data.len(), (a.listed + a.appended) * on.stride);
    assert_eq!(&on.data[..export.data.len()], &export.data[..], "on: the export's trees first, as they were");
    assert_eq!((&on.data, on.exported), (&want.data, Some(a.listed)), "on: append's rows after them");
    let again = eo_props::JsProps::load().unwrap().trees;
    assert_eq!((&again.data, again.exported), (&export.data, None), "set back off: the list as exported");
    println!("inventory trees: {} list trees, {} appended with the switch on", a.listed, a.appended);
}
