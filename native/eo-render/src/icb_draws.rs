//! (`--icb-draws`, off) The long indexed multi-draws through Metal indirect
//! command buffers instead of one Metal call per slot: the same draws in the
//! same order, at a CPU cost that does not grow with the slots (vendored
//! wgpu-hal `metal::indirect_commands`; `vendor/wgpu-hal/EARTH-ONLINE.md`).
//! It needs a second build of every render pipeline, so the switch is read
//! when the device is made; the lab toggle `icb_draws` turns their use off
//! and on in a running process that was started with the switch.

/// The pair eo-app accepts; this module reads it. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--icb-draws", "--no-icb-draws"];
/// With `--icb-draws`: the pipelines that trace rays in the fragment shader too.
/// Apart, because a ray pass that goes wrong can reset the GPU.
pub const RAY_SWITCHES: [&str; 2] = ["--icb-ray-draws", "--no-icb-ray-draws"];

fn last_of(pair: [&str; 2]) -> bool {
    std::env::args()
        .filter_map(|a| pair.iter().position(|s| *s == a))
        .next_back()
        .is_some_and(|i| i == 0)
}

fn switched_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| last_of(SWITCHES))
}

/// Before the device's first pipeline and sampler.
pub(crate) fn device_made() {
    #[cfg(target_vendor = "apple")]
    if switched_on() {
        wgpu_hal::metal::set_indirect_command_draws(true);
        wgpu_hal::metal::set_indirect_command_ray_draws(last_of(RAY_SWITCHES));
    }
}

/// Once a frame: the lab toggle.
pub(crate) fn frame() {
    #[cfg(target_vendor = "apple")]
    if switched_on() {
        wgpu_hal::metal::set_indirect_command_draws_active(crate::lab::toggle_bool("icb_draws", true));
    }
}

#[cfg(test)]
mod tests;
