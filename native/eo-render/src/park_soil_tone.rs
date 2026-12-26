//! `--park-soil-tone` / `--no-park-soil-tone` (off): a park's open earth is grey-brown soil, leaf
//! litter, grass and ivy, never red. The woodland floor's mud and leaf scans drew lake banks and
//! path edges brick brown. With the switch, park ground whose red stands well over its green
//! keeps its brightness and takes a grey-brown, with patches of ground-cover green on it.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `park_soil_tone`.

use std::sync::OnceLock;

/// The last of the ground's passes in draw.wgsl.
const HOOK: &str = "cs_apply_ground(&s, in.world, n, in.color, canopy, dpx, dpy, is_park, pre_lw);\n    }\n// sf:end\n";

const TONE: &str = "    // (`--park-soil-tone`, eo-render park_soil_tone.rs)
    if (park_ground || surveyed_park_ground) {
        let pt_lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let pt_red = smoothstep(1.15, 1.4, s.albedo.r / max(s.albedo.g, 1e-4));
        let pt_cover = smoothstep(0.46, 0.62, 0.65 * st_noise(in.world.xz / 3.3) + 0.35 * st_noise(in.world.xz / 0.9 + 5.2));
        let pt_soil = vec3<f32>(1.10, 0.98, 0.78) * pt_lum;
        let pt_green = vec3<f32>(0.72, 1.14, 0.48) * pt_lum * 1.1;
        s.albedo = mix(s.albedo, mix(pt_soil, pt_green, pt_cover * 0.85), pt_red);
    }
";

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--park-soil-tone" || s == "--no-park-soil-tone"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--park-soil-tone"));
    crate::lab::toggle_bool("park_soil_tone", asked)
}

/// draw.wgsl as the city shaders take it.
pub(crate) fn source(src: &str) -> String {
    if on() { toned(src) } else { src.to_string() }
}

pub(crate) fn toned(src: &str) -> String {
    assert_eq!(src.matches(HOOK).count(), 1, "park soil tone: the text it hooks changed");
    src.replacen(HOOK, &format!("{HOOK}{TONE}"), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn park_soil_tone_hooks_the_ground_once_and_builds() {
        let src = crate::wgsl!("draw.wgsl");
        let on = toned(src);
        assert!(on.contains("let pt_red") && on.len() > src.len());
    }
}
