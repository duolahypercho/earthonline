//! Neighborhood-scale priors for newly pinned regional PCG packages. Use
//! recorded use and material when available, and the region's existing
//! facade profile for the rest. The measured envelope remains the authority.

use super::{BERLIN, Profile};
use eo_data::osm_buildings::Footprint;

pub(super) struct Style {
    pub family: &'static str,
    pub rule: &'static str,
    pub bay: f64,
    pub pair_scale: f64,
    pub wall: &'static str,
    pub frame: &'static str,
    pub trim: &'static str,
    pub reveal: f64,
    pub sill: f64,
    pub window_ratio: f64,
    pub pair_ratio: f64,
    pub divisions: usize,
}

impl Style {
    pub(super) fn for_feature(feature: &Footprint, profile: Profile, seed: u32) -> Self {
        let use_ = match feature.tag("building:use") {
            "" if feature.tag("amenity") == "library" => "library",
            "" => feature.tag("building"),
            tag => tag,
        };
        let dwelling_wall = if profile.name == BERLIN.name {
            if seed % 3 == 0 {
                "brick-running-bond"
            } else {
                "painted-stucco"
            }
        } else {
            profile.wall
        };
        let campus_service = use_ == "university" && {
            let name = feature.tag("name").to_ascii_lowercase();
            name.contains("field services") || name.contains("central plant")
        };
        if campus_service {
            return Self {
                family: "campus-services",
                rule: "{Window:2,Pair:1,Blank:6}+",
                bay: profile.bay * 1.25,
                pair_scale: 1.25,
                wall: profile.wall,
                frame: "painted-steel-mid",
                trim: "concrete-precast",
                reveal: 0.15,
                sill: 1.18,
                window_ratio: 0.34,
                pair_ratio: 0.49,
                divisions: 1,
            };
        }
        match use_ {
            "house" | "detached" | "semidetached_house" | "terrace" => Self {
                family: "low-rise-dwelling",
                rule: "{Window:6,Pair:2,Blank:1}+",
                bay: profile.bay * 0.87,
                pair_scale: 1.3,
                wall: dwelling_wall,
                frame: "painted-white",
                trim: "cast-stone-trim",
                reveal: 0.16,
                sill: 0.84,
                window_ratio: 0.46,
                pair_ratio: 0.58,
                divisions: 1,
            },
            "apartments" | "residential" | "dormitory" | "hotel" => Self {
                family: "multi-unit-dwelling",
                rule: "{Window:5,Pair:2,Blank:1}+",
                bay: profile.bay * 0.94,
                pair_scale: 1.28,
                wall: dwelling_wall,
                frame: "painted-white",
                trim: "cast-stone-trim",
                reveal: 0.20,
                sill: 0.85,
                window_ratio: 0.47,
                pair_ratio: 0.68,
                divisions: 1,
            },
            "office" | "commercial" | "retail" => Self {
                family: "workplace",
                rule: "{Window:3,Pair:6,Blank:1}+",
                bay: profile.bay * 1.15,
                pair_scale: 1.25,
                wall: "concrete-precast",
                frame: "anodized-aluminium",
                trim: "concrete-precast",
                reveal: 0.14,
                sill: 0.83,
                window_ratio: 0.61,
                pair_ratio: 0.78,
                divisions: 2,
            },
            "library" => Self {
                family: "campus-library",
                rule: "{[Window,Pair]:5,Blank:1}+",
                bay: profile.bay * 1.04,
                pair_scale: 1.25,
                wall: profile.wall,
                frame: "anodized-aluminium",
                trim: "concrete-precast",
                reveal: 0.18,
                sill: 0.94,
                window_ratio: 0.56,
                pair_ratio: 0.70,
                divisions: 2,
            },
            "university" | "college" | "school" => Self {
                family: "campus-teaching",
                rule: "{Window:4,Pair:3,Blank:1}+",
                bay: profile.bay * 1.03,
                pair_scale: 1.28,
                wall: profile.wall,
                frame: "painted-white",
                trim: "concrete-precast",
                reveal: 0.18,
                sill: 0.88,
                window_ratio: 0.53,
                pair_ratio: 0.68,
                divisions: 2,
            },
            "sports_centre" | "sports_hall" | "stadium" => Self {
                family: "sports-hall",
                rule: "{Window:2,Pair:1,Blank:5}+",
                bay: profile.bay * 1.3,
                pair_scale: 1.2,
                wall: profile.wall,
                frame: "anodized-aluminium",
                trim: "concrete-precast",
                reveal: 0.16,
                sill: 1.28,
                window_ratio: 0.38,
                pair_ratio: 0.58,
                divisions: 1,
            },
            "warehouse" | "industrial" | "shed" | "garage" | "garages" => Self {
                family: "service-building",
                rule: "{Window:2,Pair:1,Blank:6}+",
                bay: profile.bay * 1.27,
                pair_scale: 1.35,
                wall: "corrugated-metal",
                frame: "painted-steel-mid",
                trim: "painted-steel-mid",
                reveal: 0.13,
                sill: 1.16,
                window_ratio: 0.36,
                pair_ratio: 0.55,
                divisions: 1,
            },
            _ => Self {
                family: "regional-infill",
                rule: profile.facade_rule,
                bay: profile.bay,
                pair_scale: 1.45,
                wall: profile.wall,
                frame: "painted-steel",
                trim: "cast-stone-trim",
                reveal: 0.18,
                sill: 0.9,
                window_ratio: 0.52,
                pair_ratio: 0.68,
                divisions: 1,
            },
        }
    }
}
