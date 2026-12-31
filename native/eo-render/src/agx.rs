//! One display transform for the base, photo and cinematic post passes.
//! Native by default. Prefer the verified reference table and use the shared
//! analytic fit when the optional pack is missing. Both run entirely on the GPU.
use sha2::{Digest, Sha256};
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

pub const SWITCHES: [&str; 2] = ["--agx", "--no-agx"];
const SET: eo_data::external::Set = eo_data::external::Set {
    dir: "agx",
    env: "EO_AGX_ROOT",
};
const NAME: &str = "AgX_Base_sRGB.cube";
const SHA: &str = "e707a36f3e90ee79bc342332febf91334c02ce3974cac700ece00ca9d4507491";
const BINDING: u32 = 12;
const COUNT: usize = 57 * 57 * 57;

/// Resolve a launch profile without initializing the live renderer.
pub fn choose(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    args.into_iter().fold(true, |current, arg| match arg.as_ref() {
        "--agx" => true,
        "--no-agx" => false,
        _ => current,
    })
}

#[cfg(test)]
thread_local! { pub(crate) static TEST_GLOBAL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

pub fn requested() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GLOBAL.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| choose(std::env::args()))
}

fn decode(bytes: &[u8]) -> Result<Vec<[f32; 4]>, &'static str> {
    let hash: [u8; 32] = Sha256::digest(bytes).into();
    if hash.iter().map(|b| format!("{b:02x}")).collect::<String>() != SHA {
        return Err("the AgX cube does not match the pinned sRGB transform");
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "invalid AgX text")?;
    let mut table = Vec::with_capacity(COUNT);
    let mut lines = text.lines().skip_while(|l| l.trim() != "LUT_3D_SIZE 57");
    lines.next().ok_or("expected 57 cubed")?;
    for line in lines.filter(|s| !s.trim().is_empty()) {
        let mut v = [0.0f32; 4];
        let mut fields = line.split_whitespace();
        for channel in &mut v[..3] {
            *channel = fields
                .next()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .ok_or("invalid AgX entry")?;
        }
        if fields.next().is_some() {
            return Err("unexpected AgX entry");
        }
        table.push(v);
    }
    if table.len() != COUNT {
        return Err("truncated AgX cube");
    }
    Ok(table)
}

fn load() -> Result<Vec<[f32; 4]>, &'static str> {
    let file = SET.root().ok_or("no external color pack")?.join(NAME);
    let bytes = std::fs::read(file).map_err(|_| "missing AgX_Base_sRGB.cube")?;
    decode(&bytes)
}

fn table() -> Option<&'static [[f32; 4]]> {
    static TABLE: OnceLock<Option<Vec<[f32; 4]>>> = OnceLock::new();
    if !requested() {
        return None;
    }
    TABLE.get_or_init(|| match load() {
        Ok(rgb) => {
            eprintln!("AgX: verified 57^3 sRGB table, tetrahedral, Look None");
            Some(rgb)
        }
        Err(e) => {
            eprintln!("AgX: using the native analytic fit ({e}). Run native/tools/import_agx.py with your color management directory.");
            None
        }
    }).as_deref()
}

#[cfg(test)]
thread_local! { pub(crate) static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

pub fn enabled() -> bool {
    requested()
}

/// Whether this process has the verified reference transform and its GPU buffer.
pub fn reference_table() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    table().is_some()
}

pub(crate) fn shader() -> String {
    if reference_table() {
        return crate::wgsl!("agx.wgsl").to_owned();
    }
    // Keep the fit available to the legacy room-only path with --no-agx.
    format!("const AGX_ACTIVE = {};\n{}", enabled(), crate::wgsl!("agx_fit.wgsl"))
}

pub(crate) fn upload(device: &wgpu::Device) -> Option<wgpu::Buffer> {
    table().map(|rgb| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("AgX sRGB"),
            contents: bytemuck::cast_slice(rgb),
            usage: wgpu::BufferUsages::STORAGE,
        })
    })
}

pub(crate) fn layout(
    mut entries: Vec<wgpu::BindGroupLayoutEntry>,
) -> Vec<wgpu::BindGroupLayoutEntry> {
    if reference_table() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: BINDING,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    entries
}

pub(crate) fn bind<'a>(
    table: &'a Option<wgpu::Buffer>,
    mut entries: Vec<wgpu::BindGroupEntry<'a>>,
) -> Vec<wgpu::BindGroupEntry<'a>> {
    if let Some(t) = table {
        entries.push(wgpu::BindGroupEntry {
            binding: BINDING,
            resource: t.as_entire_binding(),
        });
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(s: &str) {
        use wgpu::naga;
        let m =
            naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
    }

    #[test]
    fn agx_defaults_do_not_depend_on_camera_or_display() {
        for mode in ["--play", "--play-look", "--connect", "--hdr", "--no-hdr", "--photo-mode", "--cine-camera"] {
            assert!(choose([mode]));
            assert!(!choose(["--agx", "--no-agx", mode]));
            assert!(choose(["--no-agx", mode, "--agx"]));
        }
    }

    #[test]
    fn agx_rejects_invalid_color_pack() {
        assert!(decode(b"LUT_3D_SIZE 57\n0 0 0").is_err());
    }

    #[test]
    fn agx_all_post_paths_validate() {
        use crate::look::{self, ShaderFeatures};
        FORCE.set(true);
        crate::sun_rule::DAYLIGHT_TEST.set(true);
        for (hyper_tonemap, anamorphic) in [(false, false), (true, false), (false, true), (true, true)] {
            let f = ShaderFeatures {
                camera: true,
                camera_bits: if anamorphic { crate::cine_post::CAM_BITS_ALL } else { crate::cine_post::camera_preset_bits(0, true) },
                anamorphic,
                cinematic: true,
                hyper_tonemap,
                interior_volumes: true,
                ..ShaderFeatures::NONE
            };
            look::with_shader_features(f, || {
                let post = format!(
                    "{}\n{}\n{}\n{}",
                    look::look_common_source(),
                    look::DISPLAY_SHADER,
                    look::camera_wgsl(),
                    crate::wgsl!("look_post.wgsl")
                );
                validate(&post);
                validate(&crate::photo::shader_source());
                validate(&crate::cine_post::shader_source());
                validate(&crate::cine_post::camera_compute_source());
            });
        }
        crate::sun_rule::DAYLIGHT_TEST.set(false);
        FORCE.set(false);
    }

    // Values measured with the Blender 5.3 OCIO processor for scene-linear
    // Rec.709 -> sRGB, AgX Base, no Look. Includes ties, the upper boundary
    // and saturated colors that depart noticeably from polynomial fits.
    #[test]
    fn agx_gpu_matches_ocio() {
        if !SET.root().is_some_and(|root| root.join(NAME).exists()) {
            eprintln!("AgX reference skipped: no optional table");
            return;
        }
        let rgb = load().unwrap();
        let s = crate::wgsl!("agx.wgsl").to_owned()
            + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let swatches = array(vec3f(.18), vec3f(1.,0.,0.), vec3f(0.,1.,0.), vec3f(0.,0.,1.),
                          vec3f(.65,.29,.12), vec3f(.1,.17,.32), vec3f(0.), vec3f(65000.));
    let c = agx_linear(swatches[id.x]);
    let display = select(1.055 * pow(c, vec3f(1./2.4)) - .055, c * 12.92, c <= vec3f(.0031308));
    results[2u * id.x] = vec4f(display, 1.);
    results[2u * id.x + 1u] = vec4f(c, 1.);
}
"#;
        let expected = [
            [0.46132022, 0.46131837, 0.46135455],
            [0.8579886, 0.22408795, 0.1291891],
            [0.43245381, 0.77262747, 0.31842318],
            [0.07908835, 0.33760017, 0.82148683],
            [0.72770, 0.55249, 0.41405],
            [0.35020, 0.46261, 0.58904],
            [0.; 3],
            [1.; 3],
        ];
        let Some(rows) = crate::metal_energy_tests::read_grid_with_input(
            s,
            8,
            1,
            Some((BINDING, bytemuck::cast_slice(&rgb))),
        ) else {
            return;
        };
        assert_eq!(rows.len(), expected.len());
        for (row, target) in rows.iter().zip(expected) {
            for (value, goal) in row.iter().zip(target) {
                assert!((value - goal).abs() < 0.0002, "{value} vs {goal}");
            }
        }
    }
}
