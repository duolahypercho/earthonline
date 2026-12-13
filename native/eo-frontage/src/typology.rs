//! The typology chooser (design 5): rules R0-R6 per building, the first match
//! wins. Every condition is a dataset field, a kit archetype or an area
//! polygon; there are no year thresholds outside the documents that state them.

use serde::{Deserialize, Serialize};

/// A building's frontage type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Typology {
    /// R0: excluded (parking structure, authored, landmark, no front).
    #[default]
    None,
    /// R1: T4 storefront.
    T4Storefront,
    /// R2: T3 apartment.
    T3Apartment,
    /// R3: T1 row house (`edwardian`: T1e).
    T1Row { edwardian: bool },
    /// R4: T2 garage-under house.
    T2GarageUnder,
    /// R5: TG house in an OSM-only city.
    TgHouse,
    /// R6: TG, everything else.
    Tg,
}

/// The rule that chose the type (for the census).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Rule {
    #[default]
    R0,
    R1,
    R2,
    R3,
    R4,
    R5,
    R6,
}

use crate::input::{OpeningIn, OpeningKind, TypologyIn};

/// The ground-floor unit categories of `building-metadata/v1` that are retail
/// or restaurant (design 5, R1): the dataset's own vocabulary.
pub const RETAIL_GROUND_CATEGORIES: [&str; 6] = ["retail", "restaurant", "cafe", "convenience", "bar", "supermarket"];
/// Assessor classes of commercial store buildings (R1; the `forms` research,
/// 2023 assessor class counts).
pub const STORE_CLASSES: [&str; 5] = ["C", "FS", "FS5", "AC", "CZ"];
/// Assessor classes of apartment buildings (R2).
pub const APARTMENT_CLASSES: [&str; 3] = ["A5", "A15", "H2"];
/// Assessor classes of dwellings and flats (R3).
pub const ROW_CLASSES: [&str; 4] = ["D", "F", "DA", "TH"];
/// Assessor classes of houses and two-unit flats (R4).
pub const GARAGE_UNDER_CLASSES: [&str; 2] = ["D", "F"];
/// The assessor's own split between flats and apartments: 5 or more units is
/// an apartment building (class A5 and up; the `forms` research's Rule B).
pub const APARTMENT_UNITS_MIN: u32 = 5;
/// The most units a garage-under house holds (R4: houses and two-unit flats).
pub const GARAGE_UNDER_UNITS_MAX: u32 = 2;
/// The kit archetypes of the row house (R3).
pub const ROW_ARCHETYPES: [&str; 3] = ["victorian-row", "period-paint", "edwardian-flats"];
/// The kit archetypes with a garage under the main floor (R4).
pub const GARAGE_UNDER_ARCHETYPES: [&str; 3] = ["stucco-row", "midcentury-stucco", "cottage-garage"];
/// OSM `building=*` values of houses (R5).
pub const OSM_HOUSES: [&str; 6] = ["house", "detached", "semidetached_house", "terrace", "residential", "apartments"];

fn class_in(t: &TypologyIn, list: &[&str]) -> bool {
    t.assessor_class.as_deref().is_some_and(|c| list.contains(&c))
}

/// The first rule that matches (design 5).
pub fn choose(t: &TypologyIn, openings: &[OpeningIn], has_front: bool) -> (Typology, Rule) {
    if t.excluded.is_some() || !has_front {
        return (Typology::None, Rule::R0);
    }
    let storefront = openings.iter().any(|o| o.storey == 0 && o.kind == OpeningKind::Storefront);
    let retail_ground = t.ground_floor.iter().any(|c| RETAIL_GROUND_CATEGORIES.contains(&c.as_str()));
    if retail_ground || class_in(t, &STORE_CLASSES) || t.land_use_retail.is_some_and(|r| r > 0.0) || t.osm_shop_or_amenity || storefront {
        return (Typology::T4Storefront, Rule::R1);
    }
    if class_in(t, &APARTMENT_CLASSES) || t.residential_units.is_some_and(|u| u >= APARTMENT_UNITS_MIN) {
        return (Typology::T3Apartment, Rule::R2);
    }
    let arch = t.archetype.as_deref().unwrap_or("");
    let units = t.residential_units;
    if class_in(t, &ROW_CLASSES) && units.is_some_and(|u| (1..APARTMENT_UNITS_MIN).contains(&u)) && ROW_ARCHETYPES.contains(&arch) {
        return (Typology::T1Row { edwardian: arch == "edwardian-flats" }, Rule::R3);
    }
    let roller = openings.iter().any(|o| o.storey == 0 && o.kind == OpeningKind::Roller);
    if class_in(t, &GARAGE_UNDER_CLASSES)
        && units.is_some_and(|u| (1..=GARAGE_UNDER_UNITS_MAX).contains(&u))
        && GARAGE_UNDER_ARCHETYPES.contains(&arch)
        && roller
    {
        return (Typology::T2GarageUnder, Rule::R4);
    }
    if t.osm_only && t.osm_building.as_deref().is_some_and(|b| OSM_HOUSES.contains(&b)) {
        return (Typology::TgHouse, Rule::R5);
    }
    (Typology::Tg, Rule::R6)
}

/// The typology fields of one `building-metadata/v1` record (assessor class
/// from its `assessor-class-<X>` reason, units, ground-floor categories, year).
pub fn fields_from_metadata(record: &serde_json::Value) -> TypologyIn {
    let assessor_class = record
        .get("reasons")
        .and_then(|r| r.as_array())
        .and_then(|a| a.iter().filter_map(|v| v.as_str()).find_map(|s| s.strip_prefix("assessor-class-")))
        .map(|s| s.split_whitespace().next().unwrap_or("").to_string());
    let residential_units = record.get("residentialUnits").and_then(|v| v.as_u64()).map(|u| u as u32);
    let ground_floor = record
        .get("groundFloor")
        .and_then(|g| g.get("units"))
        .and_then(|u| u.as_array())
        .map(|a| a.iter().filter_map(|u| u.get("category").and_then(|c| c.as_str()).map(str::to_string)).collect())
        .unwrap_or_default();
    let year_built = record.get("yearBuilt").and_then(|v| v.as_i64()).map(|y| y as i32);
    TypologyIn { assessor_class, residential_units, ground_floor, year_built, ..Default::default() }
}
