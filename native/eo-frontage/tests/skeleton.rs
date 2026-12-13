//! The crate skeleton: every module declared, the source hash baked, the
//! switches off-by-default where the design says so.

#[test]
fn frontage_skeleton_modules_and_switches() {
    assert_eq!(eo_frontage::FRONTAGE_SOURCE_HASH.len(), 16, "build.rs bakes a 64-bit digest");
    // --frontage is off until the gates pass (design 9, J2): its cache tag is empty.
    assert!(!eo_frontage::switches::frontage());
    assert_eq!(eo_frontage::switches::cache_tag(), "");
    let plan = eo_frontage::FrontagePlan::empty(7, "sf-building-1");
    assert!(eo_frontage::records::records_of(&plan).is_empty());
    assert!(eo_frontage::solids::solids_of(&plan).triangles.is_empty());
    assert!(eo_frontage::mesh::pieces_of(&plan).is_empty());
    assert!(eo_frontage::props::instances_of(&plan).is_empty());
}
