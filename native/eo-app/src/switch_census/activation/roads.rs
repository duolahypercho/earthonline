//! Selections at launch. Upload success, near distances and available surfaces
//! are separate observations in the renderer's live report.
use super::{Args, Values, last_switch_in};

pub(super) fn apply(args: &Args, raw: &[String], result: &mut Values) {
    let road = eo_data::bridge_survey::RoadRequests(raw);
    let selected = |name: &str| road.selected(&format!("--{name}"), &format!("--no-{name}"));
    let enabled = |name: &str| result.get(name) == Some(&true);
    let tunnel = enabled("tunnels");
    let island = tunnel && selected("yerba-buena-section");
    let silhouette =
        !road.has("--no-golden-gate-pylons") && selected("golden-gate-pylon-silhouette");
    let net = !road.has("--no-golden-gate-net")
        && (enabled("golden-gate-surfaces") || road.has("--golden-gate-net"));
    let eligible_paving = enabled("street-pbr") && enabled("virtual-texturing");
    let grain = enabled("asphalt-cracks")
        && enabled("detail-layer")
        && args.look.cc0 != 0
        && !road.has("--no-street-asphalt-4k");
    for (name, on) in eo_render::street_render::options_in(raw) {
        let eligible = match name {
            "street-asphalt-detail" => grain,
            "vt-paving-feedback" => eligible_paving,
            _ => true,
        };
        result.insert(name.to_owned(), on && eligible && args.streets);
    }
    let warm = !road.has(eo_structures::NO_JOIN_WARM_SWITCH);
    let (groups, hold) = crate::startup::street_setup(raw);
    let options = [
        ("deck-ground", !road.has("--no-deck-ground")),
        (
            "surveyed-junction",
            !road.has("--no-surveyed-junction")
                && std::env::var_os("EO_SURVEYED_JUNCTION").is_some(),
        ),
        ("driveway-groups", groups),
        ("load-tile-hold", hold),
        ("join-warm", warm),
        (
            "first-solve-warm",
            warm && !road.has(eo_structures::NO_FIRST_SOLVE_WARM_SWITCH),
        ),
        (
            "underpass-bridge-fix",
            last_switch_in(raw, "underpass-bridge-fix").unwrap_or_else(|| {
                !std::env::var("EO_UNDERPASS_BRIDGE_FIX").is_ok_and(|s| {
                    matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "no" | "off" | "false" | "0"
                    )
                })
            }),
        ),
        (
            "tunnel-curb-alignment",
            tunnel && !road.has("--no-tunnel-curb-alignment"),
        ),
        (
            "tunnel-relief-cuts",
            tunnel && !road.has("--no-tunnel-relief-cuts"),
        ),
        (
            "tunnel-rock-clearance",
            tunnel && selected("tunnel-rock-clearance"),
        ),
        (
            "presidio-tunnel-finish",
            tunnel && selected("presidio-tunnel-finish"),
        ),
        (
            "stockton-side-lighting",
            tunnel && selected("stockton-side-lighting"),
        ),
        ("yerba-buena-section", island),
        (
            "yerba-buena-lighting",
            island && selected("yerba-buena-lighting"),
        ),
        (
            "yerba-buena-vault-finish",
            island && selected("yerba-buena-lighting") && selected("yerba-buena-vault-finish"),
        ),
        ("golden-gate-pylon-silhouette", silhouette),
        (
            "golden-gate-pylons",
            silhouette || selected("golden-gate-pylons"),
        ),
        ("golden-gate-net", net),
    ];
    result.extend(options.into_iter().map(|(name, on)| (name.to_owned(), on)));
    for name in [
        "golden-gate-floorbeams",
        "bridge-deck-markings",
        "bay-bridge-pavement",
        "bridge-wire-joints",
        "east-span-pavement",
        "dome-cladding",
        "coit-openings",
        "civic-entrance",
    ] {
        result.insert(name.to_owned(), selected(name));
    }
}
