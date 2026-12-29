//! (`--plate-blur`, opt-in) No number plate reads, at any distance: each
//! character's place on the drawn California plate holds two characters on top
//! of each other, smeared by more than a stroke and unevenly worn, so it keeps
//! a plate's look (seven dark marks in a row) and says nothing.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--plate-blur", "--no-plate-blur"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]))
}

const OFF_LINE: &str = "const AG_PLATE_BLUR: bool = false;";

/// The agents' draw source with the switch; unchanged without it.
pub(crate) fn source(src: String) -> String {
    if on() { blurred(src) } else { src }
}

fn blurred(src: String) -> String {
    src.replacen(OFF_LINE, "const AG_PLATE_BLUR: bool = true;", 1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn plate_blur_switches_the_agents_source_and_validates() {
        let f = crate::look::ShaderFeatures { car_rt: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            let cars = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                crate::agents::agents_city_source(),
                crate::agents::people_shading_wgsl(),
                crate::agents::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
            )
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
            assert!(cars.contains(super::OFF_LINE), "the line the switch rewrites");
            let on = super::blurred(cars);
            assert!(on.contains("const AG_PLATE_BLUR: bool = true;"));
            let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}"));
        });
    }
}
