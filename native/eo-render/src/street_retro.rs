//! (`--true-sources`) Retroreflection: sheeting and beaded paint send a lamp's light back
//! toward that lamp (sky_light.wgsl `sky_retro_ra`, in the lamp loop, so zero without one).
//!
//! Sign sheeting: ASTM D4956 type IV white, new, entrance -4 degrees: 360 cd/lx/m2 at 0.2
//! degrees observation, 150 at 0.5. Plates: type I white, 70 at 0.2. Lane paint with beads:
//! a coefficient of retroreflected luminance R_L of 150 mcd/m2/lx in ASTM E1710's 30 m
//! geometry (observation 1.05 degrees); roads are kept at 100 to 250 mcd/m2/lx.

#[cfg(test)]
mod tests;
