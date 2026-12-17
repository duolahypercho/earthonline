//! (`--car-paint-master`; CM4 of Docs/CAR-MATERIALS-PLAN.md) The cars' paint as a
//! layered finish: a lacquer whose lobe takes the light it reflects out of the base
//! (the white furnace holds), a base coat of pigment and flakes in place of the mixed
//! metalness, the lacquer's own normal with orange peel near the camera, and the
//! flakes' glints from every light (the sun, the sky and the probes, the street
//! lamps), each a count of the flakes facing it over their mean.
//!
//! The code sits in `// sf:CAR_PAINT` blocks of look_light.wgsl and sky_light.wgsl and
//! `// sf:CAR_PAINT_DRAW` blocks of agents_draw.wgsl; with the switch off the shaders'
//! text is byte for byte the one before. CM4 lands its lobes where SU1 (the shared
//! surface-light plan) would own them: SU1 does not exist yet, so the paint's lobes live
//! in look_light's coat branch and the clustered lights' loop behind this switch.
//!
//! Only the cars' copy of look_light and sky_light takes the code (`cars_light`, set by
//! agents.rs `agents_city_source_for` where the car features are kept): the city's,
//! the props' and the people's modules never set `lk_cp_on`, and the dead copy took the
//! city's street, blend and probe pipelines past Apple's shader compiler
//! (XPC_ERROR_CONNECTION_INTERRUPTED in the shared engine, 2026-12-17). agents_draw's
//! blocks follow the car materials (`ShaderFeatures::car_materials`), which the people's
//! module strips with the cars' light; so a module holds both halves or neither.
//!
//! Read when a pipeline is built (`look::sf_select_full`), so it switches at a restart
//! or a pipeline rebuild, not live.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CARS_LIGHT: Cell<bool> = const { Cell::new(false) };
}

/// Runs `body` with the cars' copy of look_light and sky_light being made (`on`: the car
/// features kept and the car materials on) on this thread.
pub(crate) fn with_cars_light<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = CARS_LIGHT.with(|c| c.replace(on));
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CARS_LIGHT.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// `// sf:CAR_PAINT` (look_light.wgsl, sky_light.wgsl): the switch, in the cars' copy.
pub(crate) fn light_selected() -> bool {
    car_paint_master() && CARS_LIGHT.with(|c| c.get())
}

/// `// sf:CAR_PAINT_DRAW` (agents_draw.wgsl): the switch, with the car materials.
pub(crate) fn draw_selected(f: &crate::look::ShaderFeatures) -> bool {
    car_paint_master() && f.car_materials
}

/// (`--car-paint-master` / `--no-car-paint-master`; off by default) the layered paint.
pub fn set_car_paint_master(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn car_paint_master() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED_ON.with(|s| s.get()) {
        return on;
    }
    ON.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static SCOPED_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

/// (tests) The switch on this thread alone while `body` runs: lib tests run side by side.
#[cfg(test)]
pub(crate) fn with_car_paint_master<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SCOPED_ON.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED_ON.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

#[cfg(test)]
mod tests {
    use crate::look::{ShaderFeatures, ShadowLevels, city_shader_source_variant_probes, with_shader_features};
    use wgpu::naga;

    /// With the switch the paint's code compiles into the cars' module alone: the agents'
    /// module holds both halves (look_light's and sky_light's lobes, agents_draw's layer)
    /// and validates; the city's, the props' and the people's light hold none of it.
    #[test]
    fn car_paint_compiles_into_the_cars_module_alone() {
        super::with_car_paint_master(true, || {
            with_shader_features(ShaderFeatures::ALL, || {
                let agents = super::super::physical_materials_test_source();
                for part in ["fn lk_cp_sparkle(", "fn lk_cp_tilt(", "fn ag_cp_paint(", "lk_cp_tilt(g.n)", "spec = spec * lk_cp_sparkle("] {
                    assert!(agents.contains(part), "the agents' module holds {part}");
                }
                let module = naga::front::wgsl::parse_str(&agents).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&agents)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("the agents' module with the paint: {e:?}"));
                let others = [
                    ("city", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, true)),
                    ("props", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                    ("people's light", super::super::agents_city_source_for(true, true)),
                ];
                for (what, src) in others {
                    assert!(!src.contains("lk_cp_"), "the {what} module holds none of the paint's code");
                }
            })
        });
        // and off, the agents' module holds none of it either
        super::with_car_paint_master(false, || {
            assert!(!with_shader_features(ShaderFeatures::ALL, super::super::physical_materials_test_source).contains("lk_cp_"));
        });
    }
}
