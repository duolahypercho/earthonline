//! App-layer adapter connecting `eo-street` + `eo-data` to
//! `eo_landmarks::fillmore_geary_detail` (`--no-fillmore-geary-detail`,
//! `--fillmore-geary-detail`, `--no-fillmore-geary-detail-cache`).

use eo_data::CaStandards;
use eo_landmarks::LandmarkSet;
use eo_landmarks::fillmore_geary_detail::{FILLMORE_BRIDGE_CENTER_SURVEYED, StreetQuery};
use eo_street::StreetWorld;
use std::collections::BTreeSet;
use std::path::Path;

/// Append 1:1 Fillmore Street Bridge & Geary Boulevard underpass architectural
/// structures, walkable bridge sidewalk decks, safety barrier faces, and practical
/// underpass/canopy/median lights into `set`. Uses the build-once startup disk
/// cache under `cache_dir` unless `--no-fillmore-geary-detail-cache` is passed.
/// No-op when `--no-fillmore-geary-detail` is active.
pub(crate) fn add(
    set: &mut LandmarkSet,
    standards: &CaStandards,
    sw: &StreetWorld,
    structures: Option<&eo_structures::StructureWorld>,
    cache_dir: Option<&Path>,
) {
    if !eo_landmarks::fillmore_geary_detail::enabled() {
        return;
    }
    let o = &sw.o;
    let center = eo_data::groundscale::plan(FILLMORE_BRIDGE_CENTER_SURVEYED);

    // Measure Fillmore Bridge `254466689` exact paved half-width directly from `StructureWorld`
    // (`6.90 m` for the unified `13.80 m` concrete deck, or `3.05 m` under `--no-underpass-bridge-fix`).
    let fillmore_half_width = structures
        .and_then(|st| st.deck_surface_at("254466689", center[0], center[1]))
        .map(|(_, half)| half)
        .filter(|h| h.is_finite() && *h > 2.4 && *h < 9.0)
        .unwrap_or(6.90);

    let geary_entries = sw
        .plan
        .entries
        .iter()
        .filter(|e| {
            sw.city.segments[e.road].street_name == "Geary Boulevard"
                && e.points
                    .iter()
                    .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) < 140.0)
        })
        .count();

    let bridge_mid_y = structures
        .and_then(|st| st.deck_surface_at("254466689", center[0], center[1]))
        .map(|(y, _)| y)
        .unwrap_or(0.0);

    let cache_tag = format!(
        "geary={};fh={:.3};by={:.3};streetscape={};ml={:.4};fl={:.4};og={:.4}",
        geary_entries,
        fillmore_half_width,
        bridge_mid_y,
        u8::from(o.streetscape),
        o.marking_lift,
        o.footway_lift,
        o.open_ground_lift,
    );

    let surface_at = |x: f64, z: f64| sw.surface_at(x, z, None);
    let bridge_deck_at = |x: f64, z: f64| {
        structures
            .and_then(|st| st.deck_surface_at("254466689", x, z))
            .map(|(y, _)| y)
    };
    let is_carriageway = |x: f64, z: f64| {
        matches!(sw.paved_layer_at(x, z), Some(eo_street::Layer::Carriageway))
    };
    let is_building = |x: f64, z: f64| sw.buildings.contains(x, z);
    let is_ramp = |x: f64, z: f64| matches!(sw.paved_layer_at(x, z), Some(eo_street::Layer::Ramp));

    let build_query = || {
        // Pre-warm the small Fillmore-Geary tile patch in parallel on cache miss.
        let (cx, cz) = eo_street::tile_key(center[0], center[1]);
        let mut tile_keys = BTreeSet::<(i32, i32)>::new();
        for dz in -1..=1 {
            for dx in -1..=1 {
                tile_keys.insert((cx + dx, cz + dz));
            }
        }
        let keys: Vec<(i32, i32)> = tile_keys.into_iter().collect();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(keys.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                let keys_ref = &keys;
                let next_ref = &next;
                sc.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&k) = keys_ref.get(idx) else { break };
                    let _ = sw.cached_mesh(k);
                });
            }
        });

        StreetQuery {
            surface_at: &surface_at,
            bridge_deck_at: structures.map(|_| &bridge_deck_at as &dyn Fn(f64, f64) -> Option<f64>),
            is_carriageway: &is_carriageway,
            is_building: &is_building,
            is_ramp: &is_ramp,
            marking_lift: o.marking_lift,
            fillmore_half_width,
        }
    };

    match set.add_fillmore_geary_detail(standards, cache_dir, &cache_tag, build_query) {
        Ok(Some(rep)) => {
            eprintln!(
                "fillmore-geary detail ({}): {} bridge fascias, {} fascia letters, {} blue glass panels ({} cols, {} masts), {} soffit luminaires, {} median cobra lamps ({} banners), {} fence posts, {} planter shrubs, {} baywheels docks, {} totems, {} L5 lights, {} total lights, {} tris ({:.0} ms)",
                if rep.cache_hit { "cache hit" } else { "built" },
                rep.bridge_sidewalk_decks,
                rep.fascia_letters,
                rep.blue_glass_panels,
                rep.canopy_columns,
                rep.trolley_masts,
                rep.soffit_luminaires,
                rep.median_cobra_lamps,
                rep.street_banners,
                rep.retaining_fence_posts,
                rep.planter_shrubs,
                rep.baywheels_docks,
                rep.totems,
                rep.l5_lights,
                rep.lights,
                rep.triangles,
                rep.ms,
            );
        }
        Ok(None) => {}
        Err(e) => eprintln!("warning: fillmore-geary detail not built ({e:#})"),
    }
}

/// Convert drawn world `(x, z)` into surveyed 1:1 Fillmore–Geary local `(lx, lz)` coordinates
/// (`+X = East along Geary`, `+Z = South along Fillmore`, origin at Fillmore Bridge center).
fn local_xz_and_axes(x: f64, z: f64) -> (f64, f64, [f64; 2], [f64; 2], [f64; 2]) {
    let s_end = eo_data::groundscale::plan(eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_S_SURVEYED);
    let n_end = eo_data::groundscale::plan(eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_N_SURVEYED);
    let mid = [0.5 * (s_end[0] + n_end[0]), 0.5 * (s_end[1] + n_end[1])];
    let sx = s_end[0] - n_end[0];
    let sz = s_end[1] - n_end[1];
    let span = sx.hypot(sz).max(1.0);
    let v = [sx / span, sz / span];
    let u = [v[1], -v[0]];
    let inv_gs = 1.0 / eo_data::groundscale::scale().max(1e-6);
    let dx = x - mid[0];
    let dz = z - mid[1];
    let lx = (dx * u[0] + dz * u[1]) * inv_gs;
    let lz = (dx * v[0] + dz * v[1]) * inv_gs;
    (lx, lz, mid, u, v)
}

/// True for recessed Fillmore Bridge architectural downlights (`L3` under-canopy linear LEDs and
/// `L2` underpass soffit luminaires) that carry their own meshed diffuser strips (`soffit_lenses`)
/// and must NOT spawn exposed floating white `sky_fx` glare billboard orbs above the glass canopy
/// or hanging beneath the bridge arch. Preserves `L1` `9.5 m` median cobra streetlamps and `L5`
/// storefront/lantern practicals.
pub(crate) fn is_recessed_bridge_downlight(l: &eo_landmarks::LandmarkLight) -> bool {
    if !eo_landmarks::fillmore_geary_detail::enabled() || !l.meshed_lens {
        return false;
    }
    let head_h = l.pos[1] - l.base[1];
    if !l.covered_road && head_h >= 5.0 {
        return false; // preserve L1 9.5 m median cobra streetlamps
    }
    let (lx, lz, _, _, _) = local_xz_and_axes(l.pos[0], l.pos[2]);
    lx.abs() <= 14.0 && lz.abs() <= 12.5
}

/// Convert Fillmore Bridge `L3` concealed canopy linear LEDs into clean downward `GpuShopLight`
/// practical tubes (washing the dark-brick sidewalks & softly backlighting the blue laminated glass
/// without any exposed white billboard orbs), plus emit 4 subtle dedicated linear fascia grazers
/// washing the West & East `F I L L M O R E` champagne-bronze fascia lettering at night.
pub(crate) fn architectural_shop_lights(lights: &[eo_landmarks::LandmarkLight]) -> Vec<eo_render::shop_lights::GpuShopLight> {
    if !eo_landmarks::fillmore_geary_detail::enabled() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut deck_y_sum = 0.0_f64;
    let mut deck_y_n = 0usize;

    for l in lights {
        if !is_recessed_bridge_downlight(l) || l.covered_road {
            continue;
        }
        deck_y_sum += l.base[1];
        deck_y_n += 1;
        let cd = ((l.intensity as f64 / eo_sky::night::lamp_units_per_lux()) as f32).clamp(60.0, 420.0);
        out.push(eo_render::shop_lights::interior_practical(
            [l.pos[0] as f32, l.pos[1] as f32, l.pos[2] as f32],
            [0.0, -1.0, 0.0],
            l.colour_linear,
            cd,
            l.range_m.clamp(5.0, 12.0),
            0.58,
            eo_render::shop_lights::INTERIOR_TUBE_Z_KIND,
            false,
        ));
    }

    // Subtle dedicated linear grazers washing both West (`-12.55`) & East (`+11.55`) `F I L L M O R E`
    // architectural fascia bands cleanly from just proud of the coping lip (dir.y < -0.5 so they
    // gather cleanly in both `--play-look` and `source_lighting`, with zero floating glare orbs!).
    if deck_y_n > 0 {
        let deck_y = deck_y_sum / deck_y_n as f64;
        let gs = eo_data::groundscale::scale();
        let (_, _, mid, u, v) = local_xz_and_axes(0.0, 0.0);
        for &(outer_x, out_sign) in &[(-12.55_f64 * gs, -1.0_f64), (11.55_f64 * gs, 1.0_f64)] {
            let inward_x = -out_sign;
            let dir = [
                (u[0] * inward_x * 0.52) as f32,
                -0.854_f32,
                (u[1] * inward_x * 0.52) as f32,
            ];
            let lx = outer_x + out_sign * 0.55;
            for &lz in &[-4.2_f64, 3.5_f64] {
                let wx = mid[0] + u[0] * lx + v[0] * lz;
                let wz = mid[1] + u[1] * lx + v[1] * lz;
                out.push(eo_render::shop_lights::interior_practical(
                    [wx as f32, (deck_y - 0.06) as f32, wz as f32],
                    dir,
                    [1.0, 0.90, 0.72], // warm 3400K champagne grazer for brushed bronze FILLMORE letters
                    185.0,
                    6.8,
                    2.6,
                    eo_render::shop_lights::INTERIOR_TUBE_Z_KIND,
                    false,
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod fillmore_geary_light_tests {
    use super::*;
    use eo_landmarks::LandmarkLight;

    #[test]
    fn canopy_downlights_route_to_shop_lights_and_exclude_floating_sky_orbs() {
        let s_end = eo_data::groundscale::plan(eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_S_SURVEYED);
        let n_end = eo_data::groundscale::plan(eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_N_SURVEYED);
        let mid = [0.5 * (s_end[0] + n_end[0]), 0.5 * (s_end[1] + n_end[1])];
        let sx = s_end[0] - n_end[0];
        let sz = s_end[1] - n_end[1];
        let span = sx.hypot(sz);
        let v = [sx / span, sz / span];
        let u = [v[1], -v[0]];
        let pt = |lx: f64, y: f64, lz: f64| [mid[0] + u[0] * lx + v[0] * lz, y, mid[1] + u[1] * lx + v[1] * lz];

        let l3_canopy = LandmarkLight {
            meshed_lens: true,
            covered_road: false,
            pos: pt(-11.3, 41.0, 0.0),
            base: pt(-11.3, 38.2, 0.0),
            colour_linear: [0.97, 0.93, 0.85],
            intensity: 200.0,
            range_m: 10.0,
            decay: 2.0,
            angle: 1.02,
            penumbra: 0.55,
            source_lift_m: 0.0,
        };
        let l1_cobra = LandmarkLight {
            meshed_lens: true,
            covered_road: false,
            pos: pt(-22.5, 41.5, 0.0),
            base: pt(-22.5, 32.0, 0.0),
            colour_linear: [1.0, 0.95, 0.85],
            intensity: 900.0,
            range_m: 28.0,
            decay: 2.0,
            angle: 1.20,
            penumbra: 0.45,
            source_lift_m: 0.0,
        };
        assert!(is_recessed_bridge_downlight(&l3_canopy), "L3 canopy light must suppress floating sky orb");
        assert!(!is_recessed_bridge_downlight(&l1_cobra), "L1 9.5m median cobra lamp must remain in sky lamps");

        let mut set = LandmarkSet::default();
        set.lights.push(l3_canopy);
        set.lights.push(l1_cobra);
        let shops = architectural_shop_lights(&set.lights);
        // 1 L3 canopy tube + 4 FILLMORE fascia wash tubes
        assert_eq!(shops.len(), 5, "expected 1 canopy downlight + 4 FILLMORE fascia grazers");
        for sl in &shops {
            assert!(sl.dir[1] < -0.5, "architectural shop light must aim downward for play-look gather");
        }
    }
}
