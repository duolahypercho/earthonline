//! (`--car-paint-master`; CM4 of Docs/CAR-MATERIALS-PLAN.md) The cars' paint as a
//! layered finish: a lacquer whose lobe takes the light it reflects out of the base
//! (the white furnace holds), a base coat of pigment and flakes in place of the mixed
//! metalness, the lacquer's own normal with orange peel near the camera, and the
//! flakes' glints from every light (the sun, the sky and the probes, the street
//! lamps), each a count of the flakes facing it over their mean.
//!
//! The code sits in `// sf:CAR_PAINT` blocks of look_light.wgsl, sky_light.wgsl and
//! agents_draw.wgsl; with the switch off the shaders' text is byte for byte the one
//! before. CM4 lands its lobes where SU1 (the shared surface-light plan) would own
//! them: SU1 does not exist yet, so the paint's lobes live in look_light's coat branch
//! and the clustered lights' loop behind this switch.
//!
//! Read when a pipeline is built (`look::sf_select_full`), so it switches at a restart
//! or a pipeline rebuild, not live.

use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// (`--car-paint-master` / `--no-car-paint-master`; off by default) the layered paint.
pub fn set_car_paint_master(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn car_paint_master() -> bool {
    ON.load(Ordering::Relaxed)
}
