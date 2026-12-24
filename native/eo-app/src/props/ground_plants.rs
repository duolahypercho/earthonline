//! The street's ground plants as props instances (eo-props `ground_plants`;
//! `--basin-plants`, `--kerb-plantings`, `--crack-weeds`, `--wall-ivy`), planted
//! in the props' fine cells (32 m, near the eye; props.rs `cook_fine`), so they
//! are re-planted when the date moves (their bloom) and dropped past the cells'
//! reach. Each plant's model is its species' variant for its place and bloom
//! (`variant_for`, neighbour-distinct), drawn at its own scale, turn, lean,
//! leaf tint and ground slope.

use eo_props::PropsWorld;
use eo_props::ground_plants as gp;
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2::ground_plant_models as gpm;
use eo_render::veg_family::catalog::plant_settings;
use std::collections::HashMap;

/// Set the parts the line (and the play look) asked for into eo-props: called by every
/// mode right after its arguments are parsed, before the world, the props library or
/// any shader is made (the library's models and the props shader's range follow it).
pub fn apply(args: &crate::Args) {
    eo_street::options::set_sf_street_profiles(crate::models::opt_street_switch("sf-street-profiles", false));
    eo_street::options::set_pavement_distress(
        crate::models::opt_street_switch("pavement-distress", false)
            && crate::models::opt_street_switch("street-pbr", true),
    );
    gp::set_switches(args.props2.ground_plants);
    gp::set_native_grass(args.props2.native_street_grass);
}

/// The lamp word's top byte: the lean over `ground_plant_models::LEAN_MAX`, 0-255.
pub fn lean_byte(lean: f32) -> u32 {
    ((lean / gpm::LEAN_MAX).clamp(0.0, 1.0) * 255.0).round() as u32
}

/// One plant as its instance on day `day` of the year.
pub fn instance(p: &gp::GroundPlant, day: f64) -> GpuPropInstance {
    let sp = &gp::table()[p.species as usize];
    let (x, z) = (p.pos[0], p.pos[2]);
    let bloom = gp::in_bloom(sp, x, z, day);
    let v = match p.site {
        gp::Site::Area(forms) => u32::from(forms[usize::from(!bloom)]),
        _ => gp::variant_for(sp, x, z, bloom),
    };
    GpuPropInstance {
        pos: [x as f32, p.pos[1] as f32, z as f32],
        yaw: p.yaw,
        scale: p.scale,
        model: gpm::model_of(p.species as u32, v),
        variant: p.seed & 255,
        lamp: (super::vegetation::pack_tint(p.tint) & 0x00ff_ffff) | (lean_byte(p.lean) << 24),
        slope: 0.0,
        pad: super::vegetation::pack_grad(p.grad),
    }
}

/// The ground plants of the fine cell [x0, x1) x [z0, z1) on day `day`.
pub fn cell_instances(world: &PropsWorld, palace_width: Option<f64>, x0: f64, z0: f64, x1: f64, z1: f64, day: f64, out: &mut Vec<GpuPropInstance>, counts: &mut HashMap<&'static str, usize>) {
    let mut plants = world.ground_plants_in(x0, z0, x1, z1);
    // (`weeds/joints.amount`, a live setting; unset: every weed)
    if let Some(amounts) = plant_settings::weed_amounts(plants.iter().map(|p| [p.pos[0], p.pos[2]])) {
        let mut amounts = amounts.into_iter();
        plants.retain(|p| {
            let amount = amounts.next().unwrap_or(1.0);
            p.site != gp::Site::Crack || plant_settings::keeps(eo_props::arbor::instance_hash(p.pos[0], p.pos[2]), amount)
        });
    }
    for p in &plants {
        // The mapped lagoon walk is laid by landmarks after the street
        // survey. Keep the whole rosette clear of this asphalt surface.
        if p.site == gp::Site::Crack && palace_width.is_some_and(|w| {
            let spread = gp::table()[p.species as usize].spread_m[1] * p.scale[0].max(p.scale[2]);
            eo_landmarks::palace::approach_paved(p.pos[0], p.pos[2], w + f64::from(spread))
        }) {
            continue;
        }
        out.push(instance(p, day));
        let k = match p.site {
            gp::Site::Basin => "ground plants: basins",
            gp::Site::Kerb => "ground plants: kerb strips",
            gp::Site::Crack => "ground plants: joints",
            gp::Site::Ivy => "ground plants: ivy",
            gp::Site::Area(_) => "ground plants: planted areas",
        };
        *counts.entry(k).or_insert(0) += 1;
    }
}

/// What the fine cells' planting depends on besides the place, for the ground
/// plants: the day (their bloom); 0 with every switch off, so the vegetation's
/// epoch is the one before. A change of the planted areas plants only the cells
/// it touches again (`pump_ring`).
pub fn epoch() -> u32 {
    if !gp::any() {
        return 0;
    }
    (eo_look::sun::day_of_year().round() as u32).wrapping_mul(0x9e37_79b9) | 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lean_byte_packs_as_the_shader_unpacks() {
        assert_eq!(lean_byte(0.0), 0);
        assert_eq!(lean_byte(gpm::LEAN_MAX), 255);
        let l = 0.2;
        assert!(((lean_byte(l) as f32 / 255.0 * gpm::LEAN_MAX) - l).abs() < gpm::LEAN_MAX / 255.0);
    }

    #[test]
    fn an_instance_draws_its_species_range_and_keeps_its_tint_byte() {
        let t = gp::table();
        let id = gp::species::index("oxalis").unwrap();
        let p = gp::GroundPlant { species: id as u16, site: gp::Site::Basin, pos: [10.0, 2.0, 5.0], yaw: 1.0, scale: [1.0; 3], lean: 0.1, tint: [1.0; 3], grad: [0.0; 2], seed: 7 };
        let i = instance(&p, 60.0);
        assert!(i.model >= gpm::model_of(id as u32, 0) && i.model < gpm::model_of(id as u32, t[id].variants));
        assert_eq!(i.lamp & 0x00ff_ffff, super::super::vegetation::pack_tint([1.0; 3]) & 0x00ff_ffff);
        assert!(i.lamp >> 24 > 0, "the lean rides the top byte");
    }

    #[test]
    fn with_every_switch_off_the_vegetation_epoch_is_unchanged() {
        if !gp::any() {
            assert_eq!(epoch(), 0);
        }
    }
}
