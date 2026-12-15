//! (SU1) The surface validator: every material class's measured albedo, roughness,
//! and metalness range checked against real-world references.
//!
//! Sources:
//! - Lawrence Berkeley National Laboratory, Heat Island Group, "Cool Science: Cool Pavements"
//!   (asphalt concrete new 0.04-0.06, aged 0.10-0.20; Portland-cement concrete new 0.30-0.50, aged 0.20-0.35).
//! - USGS Spectral Library v7 / Docs/ASSET-PBR-UV-SHADERS.md measured physical substrate bands
//!   (granite/stone 0.10-0.45, clay brick 0.12-0.42, stucco/plaster 0.18-0.80, bare metal 0.45-0.96,
//!    dielectric roughness 0.60-0.98, painted metal 0.28-0.62, bare metal 0.12-0.55, clear glass 0.03-0.16).
//! - 23 CFR 655 Subpart F Table 1 / SF green bike-lane aged measurements.

/// A measured class: name, linear albedo range, and source citation.
#[derive(Clone, Copy, Debug)]
pub struct ClassRange {
    pub class: &'static str,
    pub lo: f64,
    pub hi: f64,
    pub source: &'static str,
}

/// Full PBR substrate bounds: albedo, roughness, and metalness.
#[derive(Clone, Copy, Debug)]
pub struct PbrClassRange {
    pub class: &'static str,
    pub albedo: (f64, f64),
    pub rough: (f64, f64),
    pub metal: (f64, f64),
    pub source: &'static str,
}

const LBNL: &str = "LBNL Heat Island Group, Cool Pavements (2026-12-09)";
const USGS_PBR: &str = "USGS Spectral Library v7 / Docs/ASSET-PBR-UV-SHADERS.md";
const CFR_GREEN: &str = "23 CFR 655 Subpart F Table 1 + SF aged lane survey";

pub const ASPHALT_NEW: ClassRange = ClassRange { class: "asphalt, new", lo: 0.04, hi: 0.06, source: LBNL };
pub const ASPHALT_AGED: ClassRange = ClassRange { class: "asphalt, aged", lo: 0.10, hi: 0.20, source: LBNL };
pub const CONCRETE_NEW: ClassRange = ClassRange { class: "Portland-cement concrete, new", lo: 0.30, hi: 0.50, source: LBNL };
pub const CONCRETE_AGED: ClassRange = ClassRange { class: "Portland-cement concrete, aged", lo: 0.20, hi: 0.35, source: LBNL };
pub const GRANITE_SETT: ClassRange = ClassRange { class: "granite setts", lo: 0.12, hi: 0.38, source: USGS_PBR };
pub const BRICK_PAVER: ClassRange = ClassRange { class: "clay brick pavers", lo: 0.12, hi: 0.42, source: USGS_PBR };
pub const CRACK_SEAL: ClassRange = ClassRange { class: "bituminous crack seal / mastic", lo: 0.03, hi: 0.18, source: USGS_PBR };
pub const GREEN_LANE_PAINT: ClassRange = ClassRange { class: "green bike-lane paint (new to aged)", lo: 0.08, hi: 0.42, source: CFR_GREEN };

/// Full PBR physical substrate bounds for cook-time and runtime validation across all asset classes.
pub const PBR_CLASSES: [PbrClassRange; 9] = [
    PbrClassRange { class: "asphalt", albedo: (0.04, 0.22), rough: (0.62, 0.96), metal: (0.0, 0.05), source: LBNL },
    PbrClassRange { class: "concrete", albedo: (0.16, 0.52), rough: (0.62, 0.96), metal: (0.0, 0.05), source: LBNL },
    PbrClassRange { class: "stone_granite", albedo: (0.10, 0.50), rough: (0.55, 0.96), metal: (0.0, 0.05), source: USGS_PBR },
    PbrClassRange { class: "brick_terracotta", albedo: (0.10, 0.48), rough: (0.62, 0.96), metal: (0.0, 0.05), source: USGS_PBR },
    PbrClassRange { class: "stucco_plaster_wood", albedo: (0.05, 0.85), rough: (0.60, 0.96), metal: (0.0, 0.05), source: USGS_PBR },
    PbrClassRange { class: "painted_metal", albedo: (0.04, 0.82), rough: (0.28, 0.62), metal: (0.0, 0.25), source: USGS_PBR },
    PbrClassRange { class: "bare_metal", albedo: (0.38, 0.96), rough: (0.12, 0.55), metal: (0.80, 1.00), source: USGS_PBR },
    PbrClassRange { class: "clear_glass", albedo: (0.03, 0.35), rough: (0.03, 0.16), metal: (0.0, 0.05), source: USGS_PBR },
    PbrClassRange { class: "frosted_glass", albedo: (0.08, 0.65), rough: (0.22, 0.58), metal: (0.0, 0.05), source: USGS_PBR },
];

/// Validate a material sample `(mean_albedo_luma, mean_rough, mean_metal)` against a `PbrClassRange`.
pub fn validate_pbr_sample(name: &str, albedo_luma: f64, rough: f64, metal: f64, range: PbrClassRange) -> Vec<String> {
    let mut errs = Vec::new();
    if !(range.albedo.0..=range.albedo.1).contains(&albedo_luma) {
        errs.push(format!("{name}: linear albedo {albedo_luma:.3} outside {} [{:.2}, {:.2}]", range.class, range.albedo.0, range.albedo.1));
    }
    if !(range.rough.0..=range.rough.1).contains(&rough) {
        errs.push(format!("{name}: roughness {rough:.3} outside {} [{:.2}, {:.2}]", range.class, range.rough.0, range.rough.1));
    }
    if !(range.metal.0..=range.metal.1).contains(&metal) {
        errs.push(format!("{name}: metalness {metal:.3} outside {} [{:.2}, {:.2}]", range.class, range.metal.0, range.metal.1));
    }
    errs
}

/// One drawn constant: where it lives, its value and the class it must sit in.
#[derive(Clone, Copy, Debug)]
pub struct Drawn {
    pub name: &'static str,
    pub value: f64,
    pub class: ClassRange,
}

/// Every pavement and street albedo constant checked against its measured class.
pub fn drawn() -> Vec<Drawn> {
    vec![
        Drawn { name: "cc0::ASPHALT_ALBEDO (CC0 carriageway base)", value: crate::cc0::ASPHALT_ALBEDO as f64, class: ASPHALT_AGED },
        Drawn { name: "street_pbr::ASPHALT_ALBEDO (play carriageway)", value: crate::street_pbr::ASPHALT_ALBEDO, class: ASPHALT_AGED },
        Drawn { name: "street_pbr::GUTTER_ALBEDO", value: crate::street_pbr::GUTTER_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "street_pbr::CONCRETE_PAVER_ALBEDO", value: crate::street_pbr::CONCRETE_PAVER_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "look::CONCRETE_AGED_ALBEDO (walk)", value: crate::look::CONCRETE_AGED_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "weathering::WALK_ALBEDO (aged walk)", value: crate::weathering::WALK_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "garage_lights::DECK_ALBEDO (garage deck)", value: crate::garage_lights::DECK_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "street_pbr::SETT_ALBEDO (granite setts)", value: crate::street_pbr::SETT_ALBEDO, class: GRANITE_SETT },
        Drawn { name: "street_pbr::BRICK_PAVER_ALBEDO (clay brick pavers)", value: crate::street_pbr::BRICK_PAVER_ALBEDO, class: BRICK_PAVER },
        Drawn { name: "street_pbr::SEAL_ALBEDO (crack seal)", value: crate::street_pbr::SEAL_ALBEDO, class: CRACK_SEAL },
        Drawn { name: "street_pbr::SEAL_ALBEDO_AGED (aged crack seal)", value: crate::street_pbr::SEAL_ALBEDO_AGED, class: CRACK_SEAL },
    ]
}

/// Remaining organic/debris inclusions whose per-item reflectance depends on local detritus.
pub const UNRANGED: [&str; 2] = [
    "weathering::GUM_ALBEDO / CRACK_ALBEDO / SNAKE_ALBEDO / LEAF_ALBEDO (heterogeneous detritus)",
    "kit-material-specs.json painted architectural hues (checked per-substrate by eo_assets::validate)",
];

/// The validator's failures: each drawn constant outside its class.
pub fn failures() -> Vec<String> {
    drawn()
        .into_iter()
        .filter(|d| !(d.class.lo..=d.class.hi).contains(&d.value))
        .map(|d| format!("{} = {:.3} outside {} {:.2}-{:.2} ({})", d.name, d.value, d.class.class, d.class.lo, d.class.hi, d.class.source))
        .collect()
}

/// The albedo ratio of the play carriageway to the aged walk, and the band the two classes
/// allow (aged asphalt over aged concrete, lowest to highest).
pub fn asphalt_over_walk() -> (f64, f64, f64) {
    (
        crate::street_pbr::ASPHALT_ALBEDO / crate::weathering::WALK_ALBEDO,
        ASPHALT_AGED.lo / CONCRETE_AGED.hi,
        ASPHALT_AGED.hi / CONCRETE_AGED.lo,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pavement_constant_is_in_its_class() {
        let f = failures();
        assert!(f.is_empty(), "surface validator failures:\n{}", f.join("\n"));
    }

    /// The check is checked: a planted value outside its class is found.
    #[test]
    fn a_planted_fault_is_found() {
        let d = Drawn { name: "planted", value: 0.30, class: ASPHALT_AGED };
        assert!(!(d.class.lo..=d.class.hi).contains(&d.value));
        assert!((ASPHALT_AGED.lo..=ASPHALT_AGED.hi).contains(&0.14));
        let bad_metal = validate_pbr_sample("bad_dielectric", 0.92, 0.01, 0.9, PBR_CLASSES[1]);
        assert_eq!(bad_metal.len(), 3, "expected albedo, roughness, and metalness violations: {bad_metal:?}");
        let good_metal = validate_pbr_sample("stainless", 0.72, 0.28, 0.95, PBR_CLASSES[6]);
        assert!(good_metal.is_empty(), "valid bare metal failed: {good_metal:?}");
    }

    /// The carriageway over the walk, as albedo, sits inside what the two aged classes allow.
    #[test]
    fn asphalt_over_walk_albedo_is_physical() {
        let (r, lo, hi) = asphalt_over_walk();
        assert!(r >= lo && r <= hi, "{r:.3} outside {lo:.3}-{hi:.3}");
    }
}
