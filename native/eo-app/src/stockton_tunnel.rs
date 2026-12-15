//! Stockton Tunnel South Portal & Stockton St 1:1 corridor hero placement
//! (`--no-stockton-tunnel` disables all hero GLBs and corridor civil geometry).
//!
//! Loads the SHA-256-verified Blender `F_UV0_MAPS` hero GLBs built by
//! `scripts/blender-landmarks/build_stockton_portal_hero.py`:
//! - `stockton_tunnel_portal_hero`: 1914 Beaux-Arts triple-arch limestone south
//!   portal facade, paired Tuscan columns, dentil cornice, Bush St stone
//!   balustrade, backlit cobalt `QUIET THROUGH TUNNEL` plaque & `13'-0"` diamond.
//! - `sutter_stockton_ivy_hero`: Lush draping English ivy (*Hedera helix*)
//!   cascade over Sutter-Stockton Garage (`444 Stockton St`) NW Bush St spandrel.

use eo_landmarks::stockton_tunnel_detail::{
    BUS_BULB_S_END, BUS_BULB_S_START, PORTAL_MOUTH_SURVEYED, PortalInputs, SUTTER_STOCKTON_SURVEYED,
};
use eo_render::authored::{MaterialTable, Uv0HeroLibrary, Uv0HeroPlacement};
use eo_render::cc0_decals::{
    DK_BRIDGE_DECK_WEAR, DK_BRIDGE_JOINT_GRIME, DK_BRIDGE_RUST_STREAK, DK_PLAZA_PATINA,
    DK_STATION_VAULT_STREAK, Decal, WORLD_DECAL_BAND_FLOOR, WORLD_DECAL_BAND_WALL, WorldDecal,
};
use eo_render::scene::ObjectKind;
use eo_structures::{StocktonPortalAnchor, StocktonRampAnchor, StructureWorld};
use std::path::Path;

pub const PROVENANCE_REL: &str = "public/assets/landmarks/stockton-tunnel/stockton-tunnel.provenance.json";
pub const MATERIAL_PREFIX: &str = "stockton-tunnel/";
pub const KEY_PORTAL: &str = "stockton_tunnel_portal_hero";
pub const KEY_IVY: &str = "sutter_stockton_ivy_hero";

/// Load and SHA-256-verify the Stockton Tunnel hero GLB library.
pub fn load_library(repo_root: &Path, materials: &mut MaterialTable) -> Uv0HeroLibrary {
    Uv0HeroLibrary::load_provenance(repo_root, PROVENANCE_REL, MATERIAL_PREFIX, materials)
}

/// Right-handed Y-up yaw (rad) aligning glTF `+Z` `(sin(yaw), 0, cos(yaw))` with `[dx, dz]`.
#[inline]
fn yaw_from_z_axis(dx: f64, dz: f64) -> f32 {
    dx.atan2(dz) as f32
}

/// Build `PortalInputs` for `eo_landmarks::stockton_tunnel_detail` from surveyed
/// corridor geometry (used during landmark set construction before structures join,
/// or upgraded with solved anchors when available).
pub fn surveyed_portal_inputs(
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
) -> PortalInputs {
    let mouth = eo_data::groundscale::plan(eo_landmarks::stockton_tunnel_detail::PORTAL_MOUTH_SURVEYED);
    let bush = eo_data::groundscale::plan(eo_landmarks::stockton_tunnel_detail::BUSH_STOCKTON_SURVEYED);
    let north = [-0.1592, -0.9872];
    let east = [-north[1], north[0]];
    // Portal headwall sits on the true south face of Bush St (~0.9 m north of OSM mouth).
    let px = mouth[0] + north[0] * 0.90;
    let pz = mouth[1] + north[1] * 0.90;
    let py = surface_at(mouth[0], mouth[1]);
    let bush_y = ground_at(bush[0], bush[1]).max(py + 6.8);

    // Surveyed Sutter-Stockton Garage exit ramp (OSM 28843606): (1096.4, -1307.3) -> (1084.4, -1358.9)
    let r0 = eo_data::groundscale::plan([1096.4, -1307.3]);
    let r1 = eo_data::groundscale::plan([1084.4, -1358.9]);
    let y0 = surface_at(r0[0], r0[1]) + 3.4;
    let y1 = bush_y;
    let rdx = r1[0] - r0[0];
    let rdz = r1[1] - r0[1];
    let rlen = rdx.hypot(rdz).max(1.0);
    // West normal facing Stockton St roadway
    let west = [rdz / rlen, -rdx / rlen];
    let mut ramp_stations = Vec::new();
    for k in 0..=8 {
        let t = (k as f64) / 8.0;
        ramp_stations.push([
            r0[0] + rdx * t,
            y0 + (y1 - y0) * t,
            r0[1] + rdz * t,
            2.15,
            west[0],
            west[1],
        ]);
    }
    PortalInputs {
        portal_center: Some([px, py, pz]),
        portal_north: north,
        portal_east: east,
        portal_crown_y: py + 5.4,
        portal_top_y: bush_y,
        ramp_stations,
    }
}

/// Build `Uv0HeroPlacement` instances for the 1914 Stockton Tunnel South Portal
/// and the Sutter-Stockton Garage NW English ivy cascade, anchored directly to
/// `StructureWorld::stockton_south_portal()` when solved (or surveyed fallback).
pub fn hero_placements(
    structures: Option<&StructureWorld>,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
) -> Vec<(&'static str, Uv0HeroPlacement)> {
    let mut out = Vec::new();

    let portal: StocktonPortalAnchor = structures
        .and_then(|s| s.stockton_south_portal())
        .unwrap_or_else(|| {
            let inp = surveyed_portal_inputs(surface_at, ground_at);
            let c = inp.portal_center.unwrap();
            StocktonPortalAnchor {
                center: c,
                north_tan: inp.portal_north,
                east_right: inp.portal_east,
                road_half_w: 5.5,
                wall_east: 6.4,
                wall_west: 6.4,
                crown_y: inp.portal_crown_y,
                top_y: inp.portal_top_y,
            }
        });

    let south = [-portal.north_tan[0], -portal.north_tan[1]];
    let yaw_portal = yaw_from_z_axis(south[0], south[1]);
    // Seat the 1914 Beaux-Arts triple-arch limestone facade directly on the true
    // south face of Bush St (just north of `PORTAL_MOUTH_SURVEYED`), standing cleanly
    // in front of `eo-structures`' flat tan approach headwall so all 4 paired fluted
    // Tuscan columns, triple arches, circular medallions, 34 carved dentils, Bush St
    // stone balustrade, backlit cobalt 'QUIET THROUGH TUNNEL' plaque & '13'-0"'
    // diamond read 100% unobstructed from Sutter St and mid-block Stockton St!
    let mouth = eo_data::groundscale::plan(eo_landmarks::stockton_tunnel_detail::PORTAL_MOUTH_SURVEYED);
    let bush = eo_data::groundscale::plan(eo_landmarks::stockton_tunnel_detail::BUSH_STOCKTON_SURVEYED);
    let road_y = surface_at(mouth[0], mouth[1]);
    let bush_y = ground_at(bush[0], bush[1]).max(portal.top_y).max(road_y + 6.9);
    // Stand flush on the visible south retaining face (~0.9 m north of OSM mouth point)
    let face_x = mouth[0] + portal.north_tan[0] * 0.90;
    let face_z = mouth[1] + portal.north_tan[1] * 0.90;
    let headwall_h = (bush_y - road_y).max(6.8);
    let sx = 1.00_f32;
    let sy = (headwall_h / 7.16).clamp(0.95, 1.18) as f32;

    out.push((
        KEY_PORTAL,
        Uv0HeroPlacement::new([face_x as f32, (road_y - 0.12) as f32, face_z as f32], yaw_portal)
            .with_scale([sx, sy, 1.0])
            .with_kind(ObjectKind::Landmark),
    ));

    // Sutter-Stockton Garage (444 Stockton) NW corner English ivy cascades (Wikimedia Photo 1):
    // 1. West facade spandrel draping right over the concrete parapet above the cantilevered exit ramp top.
    let ramp: Option<StocktonRampAnchor> = structures.and_then(|s| s.stockton_garage_ramp());
    let ivy_w_pt = ramp
        .as_ref()
        .and_then(|r| r.stations.last().copied())
        .map(|s| [s[0] - s[4] * 2.55, s[1] + 1.55, s[2] - s[5] * 2.55])
        .unwrap_or_else(|| {
            let p = eo_data::groundscale::plan([1088.2, -1355.0]);
            [p[0], bush_y + 1.2, p[1]]
        });
    let west = [-portal.east_right[0], -portal.east_right[1]];
    out.push((
        KEY_IVY,
        Uv0HeroPlacement::new([ivy_w_pt[0] as f32, ivy_w_pt[1] as f32, ivy_w_pt[2] as f32], yaw_from_z_axis(west[0], west[1]))
            .with_scale([1.15, 1.15, 1.0])
            .with_kind(ObjectKind::Landmark),
    ));

    // 2. North (Bush St) NW concrete spandrel cascade wrapping the garage corner
    let ivy_n_pt = eo_data::groundscale::plan([1096.2, -1366.8]);
    let ivy_n_y = ground_at(ivy_n_pt[0], ivy_n_pt[1]).max(bush_y) + 2.5;
    out.push((
        KEY_IVY,
        Uv0HeroPlacement::new(
            [ivy_n_pt[0] as f32, ivy_n_y as f32, ivy_n_pt[1] as f32],
            yaw_from_z_axis(portal.north_tan[0], portal.north_tan[1]),
        )
        .with_scale([1.15, 1.0, 1.0])
        .with_kind(ObjectKind::Landmark),
    ));

    out
}

/// Build Y-banded 4K PBR world weathering decals (`cc0_decals`) across the
/// Stockton Tunnel South Portal, 22 m poured-concrete bus pad, terracotta-red
/// Muni transit lane, curved 429 Stockton bus bulb, and cantilevered exit ramp:
/// - `DK_BRIDGE_DECK_WEAR`: dual-wheel tire polish along the red bus lane & concrete bus pad;
/// - `DK_BRIDGE_JOINT_GRIME`: rear-axle Muni diesel/oil dwell stains & slab saw-cut grime;
/// - `DK_PLAZA_PATINA`: commuter foot wear on the 429 Stockton bus bulb & cornice rain drips;
/// - `DK_STATION_VAULT_STREAK`: lower portal pier splash grime & soffit seepage;
/// - `DK_BRIDGE_RUST_STREAK`: cantilevered concrete ramp parapet runoff streaks.
pub fn world_decals(
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
) -> Vec<Decal> {
    let mut out = Vec::new();
    let sutter = eo_data::groundscale::plan(SUTTER_STOCKTON_SURVEYED);
    let portal_m = eo_data::groundscale::plan(PORTAL_MOUTH_SURVEYED);
    let dx = portal_m[0] - sutter[0];
    let dz = portal_m[1] - sutter[1];
    let len = dx.hypot(dz).max(1.0);
    let north = [dx / len, dz / len];
    let east = [-north[1], north[0]];
    let ax_n = [north[0] as f32, north[1] as f32];
    let ax_e = [east[0] as f32, east[1] as f32];
    let st_pt = |s: f64, u: f64| -> [f64; 2] {
        [sutter[0] + north[0] * s + east[0] * u, sutter[1] + north[1] * s + east[1] * u]
    };

    // 1. Muni 30/45 dual-wheel tire polish & center grime along the terracotta-red transit lane
    for (idx, &s) in [14.0_f64, 24.0, 32.0].iter().enumerate() {
        let p = st_pt(s, -3.20);
        let y = surface_at(p[0], p[1]) as f32;
        out.push(
            WorldDecal::new([p[0] as f32, y, p[1] as f32], ax_n, [5.6, 1.45], DK_BRIDGE_DECK_WEAR, 0.17 + idx as f32 * 0.23)
                .with_band(WORLD_DECAL_BAND_FLOOR)
                .with_intensity(1.15)
                .to_decal(),
        );
    }

    // 2. Concrete bus pad (`429 Stockton`) heavy braking skids, diesel/oil rear-axle dwell spots & joint grime
    let pad_mid_s = 0.5 * (BUS_BULB_S_START + BUS_BULB_S_END);
    for (idx, &s) in [BUS_BULB_S_START + 3.5, pad_mid_s, BUS_BULB_S_END - 2.5].iter().enumerate() {
        let p = st_pt(s, -3.20);
        let y = surface_at(p[0], p[1]) as f32;
        out.push(
            WorldDecal::new([p[0] as f32, y, p[1] as f32], ax_n, [4.2, 1.40], DK_BRIDGE_JOINT_GRIME, 0.31 + idx as f32 * 0.19)
                .with_band(WORLD_DECAL_BAND_FLOOR)
                .with_alt(true)
                .with_intensity(1.30)
                .to_decal(),
        );
        // Transverse saw-cut expansion joint grime seam across the concrete bus pad
        out.push(
            WorldDecal::new([p[0] as f32, y, p[1] as f32], ax_e, [1.45, 0.55], DK_BRIDGE_JOINT_GRIME, 0.53 + idx as f32 * 0.13)
                .with_band(WORLD_DECAL_BAND_FLOOR)
                .with_alt(false)
                .with_intensity(1.10)
                .to_decal(),
        );
    }

    // 3. Curved 429 Stockton bus bulb & west/east commuter sidewalk foot-traffic patina
    for (idx, &(s, u, hl, hw)) in [
        (pad_mid_s, -5.05_f64, 9.5_f64, 1.55_f64),
        (24.0, -5.85, 11.0, 1.45),
        (46.0, 5.85, 16.0, 1.65),
    ]
    .iter()
    .enumerate()
    {
        let p = st_pt(s, u);
        let y = surface_at(p[0], p[1]) as f32;
        out.push(
            WorldDecal::new([p[0] as f32, y, p[1] as f32], ax_n, [hl as f32, hw as f32], DK_PLAZA_PATINA, 0.11 + idx as f32 * 0.29)
                .with_band(WORLD_DECAL_BAND_FLOOR)
                .with_alt(false)
                .with_intensity(1.10)
                .to_decal(),
        );
    }

    // 4. 1914 Stockton Tunnel South Portal lower pier splash grime & cornice rainwater drips (vertical wall band)
    let py = surface_at(portal_m[0], portal_m[1]) as f32;
    for (idx, &u_pier) in [-9.2_f64, -7.1, 7.1, 9.2].iter().enumerate() {
        let p = [portal_m[0] + east[0] * u_pier, portal_m[1] + east[1] * u_pier];
        out.push(
            WorldDecal::new([p[0] as f32, py + 2.2, p[1] as f32], ax_e, [2.2, 1.5], DK_STATION_VAULT_STREAK, 0.21 + idx as f32 * 0.17)
                .with_band(WORLD_DECAL_BAND_WALL)
                .with_intensity(1.05)
                .to_decal(),
        );
    }
    // Upper portal balustrade & cornice rainwater patina streaks
    out.push(
        WorldDecal::new([portal_m[0] as f32, py + 6.4, portal_m[1] as f32], ax_e, [11.8, 1.8], DK_PLAZA_PATINA, 0.67)
            .with_band(WORLD_DECAL_BAND_WALL)
            .with_alt(true)
            .with_intensity(1.15)
            .to_decal(),
    );

    // 5. Cantilevered Sutter-Stockton Garage exit ramp concrete parapet runoff & exhaust soot streaks
    let r0 = eo_data::groundscale::plan([1096.4, -1307.3]);
    let r1 = eo_data::groundscale::plan([1084.4, -1358.9]);
    let bush = eo_data::groundscale::plan(eo_landmarks::stockton_tunnel_detail::BUSH_STOCKTON_SURVEYED);
    let y_r0 = surface_at(r0[0], r0[1]) + 3.4;
    let y_r1 = ground_at(bush[0], bush[1]).max(f64::from(py) + 6.8);
    for k in 0..4 {
        let t = (k as f64 + 0.5) / 4.0;
        let rx = r0[0] + (r1[0] - r0[0]) * t;
        let rz = r0[1] + (r1[1] - r0[1]) * t;
        let ry = (y_r0 + (y_r1 - y_r0) * t) as f32;
        out.push(
            WorldDecal::new([rx as f32, ry, rz as f32], ax_n, [6.5, 2.4], DK_BRIDGE_RUST_STREAK, 0.41 + k as f32 * 0.17)
                .with_band(WORLD_DECAL_BAND_WALL)
                .with_alt(true)
                .with_intensity(1.05)
                .to_decal(),
        );
    }

    out
}
