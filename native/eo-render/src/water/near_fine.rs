//! `--sea-near-fine` (off): a sea patch within the gate's distance that the pyramid's coarse test
//! keeps is tested again over finer texels (water_near.wgsl). One near patch drawn runs the FFT
//! and the frame copy, and the coarse test keeps a patch for one far pixel well outside its box.
//! A dropped patch has no pixel that passes the depth test, so its own draw adds nothing.
//! Lab toggle `sea_near_fine` (0 or 1; the second cull is built only with the switch or in the lab).

use std::sync::LazyLock;

pub const SWITCHES: [&str; 2] = ["--sea-near-fine", "--no-sea-near-fine"];
const TOGGLE: &str = "sea_near_fine";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub(super) fn launched_in(args: &[String]) -> bool {
    crate::facade::last_switch(args, SWITCHES[0], SWITCHES[1])
}

fn launched() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| launched_in(crate::rt_gi::process_args()));
    *ON
}

pub(super) fn built() -> bool {
    launched() || crate::lab::enabled()
}

pub(super) fn active() -> bool {
    crate::lab::toggle_bool(TOGGLE, launched())
}

/// The pyramid as the game binds it.
const READ: &str = "
fn sn_levels() -> u32 { return textureNumLevels(hzb); }
fn sn_dims(level: u32) -> vec2<u32> { return textureDimensions(hzb, level); }
fn sn_depth(t: vec2<u32>, level: u32) -> f32 { return textureLoad(hzb, t, level).r; }
";

const COARSE: &str = "fn patch_occluded(mn: vec3<f32>, mx: vec3<f32>, vp: mat4x4f) -> bool { return hzb_occluded(mn, mx, vp, hzb_info.screen.xy); }\n";

/// The pyramid cull's module (`coarse`, as water.rs makes it) with the finer second test.
pub(super) fn source(coarse: &str) -> String {
    assert_eq!(coarse.matches(COARSE).count(), 1, "the sea cull's occlusion test");
    let fine = format!(
        "{}{READ}const SN_NEAR_M: f32 = {:?};\nfn patch_occluded(mn: vec3<f32>, mx: vec3<f32>, vp: mat4x4f) -> bool {{\n    if (hzb_occluded(mn, mx, vp, hzb_info.screen.xy)) {{ return true; }}\n    return distance(clamp(wu.cam.xyz, mn, mx), wu.cam.xyz) < SN_NEAR_M && sn_box_hidden(mn, mx, vp, hzb_info.screen.xy);\n}}\n",
        crate::wgsl!("../water_near.wgsl"),
        super::GATE_NEAR_M
    );
    coarse.replace(COARSE, &fine)
}

#[cfg(test)]
#[path = "near_fine_tests.rs"]
mod tests;
