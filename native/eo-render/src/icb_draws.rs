//! (`--icb-draws`, off) The long indexed multi-draws through Metal indirect
//! command buffers instead of one Metal call per slot: the same draws in the
//! same order, at a CPU cost that does not grow with the slots (vendored
//! wgpu-hal `metal::indirect_commands`; `vendor/wgpu-hal/EARTH-ONLINE.md`).
//! It needs a second build of the render pipelines it takes, so the switches are
//! read when the device is made. `--icb-draws` takes the pipelines without a
//! colour target (shadows, sun pages, depth passes); `--icb-colour-draws` with
//! it the others too. In a running process started with the switch the lab
//! toggle `icb_draws` chooses: 0 off, 1 depth only, 2 all that were built.

/// The pair eo-app accepts; this module reads it. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--icb-draws", "--no-icb-draws"];
/// With `--icb-draws`: the pipelines that trace rays in the fragment shader too.
/// Apart, because a ray pass that goes wrong can reset the GPU.
pub const RAY_SWITCHES: [&str; 2] = ["--icb-ray-draws", "--no-icb-ray-draws"];
/// With `--icb-draws`: the pipelines with a colour target too. Apart, because
/// their picture is not yet proven the same.
pub const COLOUR_SWITCHES: [&str; 2] = ["--icb-colour-draws", "--no-icb-colour-draws"];

fn colour_switched_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::facade::last_switch(crate::rt_gi::process_args(), "--icb-colour-draws", "--no-icb-colour-draws"))
}

/// The lab's value for `icb_draws`, else what the switches ask for.
fn level(toggle: Option<&str>, colour: bool) -> u8 {
    match toggle.map(str::trim) {
        Some("0" | "false" | "off" | "no") => 0,
        Some("1" | "true" | "on" | "yes") => 1,
        Some("2") => 2,
        _ => 1 + u8::from(colour),
    }
}

fn switched_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::facade::last_switch(crate::rt_gi::process_args(), "--icb-draws", "--no-icb-draws"))
}

/// The level for the frame about to be recorded.
fn now(colour: bool) -> u8 {
    level(crate::lab::toggle("icb_draws").as_deref(), colour)
}

/// Before the device's first pipeline and sampler.
pub(crate) fn device_made() {
    #[cfg(target_vendor = "apple")]
    if switched_on() {
        wgpu_hal::metal::set_indirect_command_draws(true);
        let rays = crate::facade::last_switch(crate::rt_gi::process_args(), "--icb-ray-draws", "--no-icb-ray-draws");
        wgpu_hal::metal::set_indirect_command_ray_draws(rays);
        wgpu_hal::metal::set_indirect_command_colour_draws(colour_switched_on());
    }
}

/// Once a frame: the lab toggle.
pub(crate) fn frame() {
    #[cfg(target_vendor = "apple")]
    if switched_on() {
        wgpu_hal::metal::set_indirect_command_draws_level(now(colour_switched_on()));
    }
}

#[cfg(test)]
mod tests;
