//! (SU1) The surface validator: every pavement albedo constant the shaders draw, checked
//! against the measured range of its material class.
//!
//! Ranges are solar reflectance (albedo) of pavements, Lawrence Berkeley National
//! Laboratory, Heat Island Group, "Cool Science: Cool Pavements"
//! (heatisland.lbl.gov/coolscience/cool-pavements, read 2026-12-09):
//! asphalt concrete new 0.05, aged 0.10-0.20; Portland-cement concrete new 0.30-0.50,
//! aged 0.20-0.35. Darker inclusions (seal, gum, cracks, leaf litter) and classes the
//! page does not measure (granite setts, clay brick pavers, wall finishes, metals) are
//! not judged here yet: they are listed in `UNRANGED` so the gap is visible.
//!
//! The check is a test (`every_pavement_constant_is_in_its_class`): a constant moved
//! outside its class fails the build's tests, so the validator's failures stay at zero.

/// A measured class: name, the albedo range, and where it comes from.
#[derive(Clone, Copy, Debug)]
pub struct ClassRange {
    pub class: &'static str,
    pub lo: f64,
    pub hi: f64,
    pub source: &'static str,
}

const LBNL: &str = "LBNL Heat Island Group, Cool Pavements (2026-12-09)";

pub const ASPHALT_NEW: ClassRange = ClassRange { class: "asphalt, new", lo: 0.04, hi: 0.06, source: LBNL };
pub const ASPHALT_AGED: ClassRange = ClassRange { class: "asphalt, aged", lo: 0.10, hi: 0.20, source: LBNL };
pub const CONCRETE_NEW: ClassRange = ClassRange { class: "Portland-cement concrete, new", lo: 0.30, hi: 0.50, source: LBNL };
pub const CONCRETE_AGED: ClassRange = ClassRange { class: "Portland-cement concrete, aged", lo: 0.20, hi: 0.35, source: LBNL };

/// One drawn constant: where it lives, its value and the class it must sit in.
#[derive(Clone, Copy, Debug)]
pub struct Drawn {
    pub name: &'static str,
    pub value: f64,
    pub class: ClassRange,
}

/// Every pavement albedo the street and walk shaders draw as a class mean.
pub fn drawn() -> Vec<Drawn> {
    vec![
        Drawn { name: "cc0::ASPHALT_ALBEDO (CC0 carriageway base)", value: crate::cc0::ASPHALT_ALBEDO as f64, class: ASPHALT_AGED },
        Drawn { name: "street_pbr::ASPHALT_ALBEDO (play carriageway)", value: crate::street_pbr::ASPHALT_ALBEDO, class: ASPHALT_AGED },
        Drawn { name: "street_pbr::GUTTER_ALBEDO", value: crate::street_pbr::GUTTER_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "street_pbr::CONCRETE_PAVER_ALBEDO", value: crate::street_pbr::CONCRETE_PAVER_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "look::CONCRETE_AGED_ALBEDO (walk)", value: crate::look::CONCRETE_AGED_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "weathering::WALK_ALBEDO (aged walk)", value: crate::weathering::WALK_ALBEDO, class: CONCRETE_AGED },
        Drawn { name: "garage_lights::DECK_ALBEDO (garage deck)", value: crate::garage_lights::DECK_ALBEDO, class: CONCRETE_AGED },
    ]
}

/// Drawn albedo constants with no measured class range yet (the next references to find).
pub const UNRANGED: [&str; 8] = [
    "street_pbr::SETT_ALBEDO (granite setts)",
    "street_pbr::BRICK_PAVER_ALBEDO (clay brick pavers)",
    "street_pbr::SEAL_ALBEDO / SEAL_ALBEDO_AGED (crack seal)",
    "street_pbr::AGG_FILM_ALBEDO / AGG_MASTIC_ALBEDO",
    "weathering::GUM_ALBEDO / CRACK_ALBEDO / SNAKE_ALBEDO / LEAF_ALBEDO",
    "kit-material-specs.json wall finishes (brick, stucco, stone, clapboard)",
    "metals (painted steel, anodized aluminium, corrugated)",
    "the scanned sets' own means (cc0-manifest.json; measured at cook, not ranged)",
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
    }

    /// The carriageway over the walk, as albedo, sits inside what the two aged classes allow.
    #[test]
    fn asphalt_over_walk_albedo_is_physical() {
        let (r, lo, hi) = asphalt_over_walk();
        assert!(r >= lo && r <= hi, "{r:.3} outside {lo:.3}-{hi:.3}");
    }
}
