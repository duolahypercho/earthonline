//! Preserve native perspective interpolation (including the selected mip
//! bias). Only the existing visibility pass supplies hardware gradients.
use super::cutout;

// At most 11 MiB, carved out of the existing owner allocation only when
// direct UV0 maps are in use. A collision leaves the ordinary sample live.
const CELLS: u32 = 131_071;
const WORDS: u32 = 21;
pub(super) const PAYLOAD: u64 = 4 * (WORDS - 1) as u64 * CELLS as u64;
pub(super) const BYTES: u64 = 4 * WORDS as u64 * CELLS as u64;

pub(super) fn supported(limits: &wgpu::Limits, slots: u32, existing: u64) -> bool {
    // Two stamp bits in addition to the flat model receipt.
    slots < (1 << 17)
        && limits.max_bind_groups >= 2
        && limits.max_storage_buffers_per_shader_stage >= 12
        && limits.max_sampled_textures_per_shader_stage >= 3
        && limits.max_samplers_per_shader_stage >= 1
        && existing + BYTES
            <= limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
        && existing + BYTES < 1 << 32
}

pub(super) fn requested(init: &crate::RendererInit<'_>) -> bool {
    let sf = crate::look::shader_features();
    // Dynamic model slots are placeholders at startup. Their authored
    // material rows and kit layer bounds already exist.
    (sf.uv0_maps || sf.park_aaa || sf.supermarket)
        && init.materials.iter().any(|m| {
            m.flags == crate::authored::F_UV0_MAPS
                && m.base[3] == 1.
                && m.emissive[3] >= 0.
                && m.params[3] >= 0.
                && (m.layer as u32) < init.kit_layers
        })
}

fn parts() -> [String; 4] {
    let src = crate::wgsl!("uv0.wgsl");
    let (common, rest) = src.split_once("// BEGIN VISIBILITY").unwrap();
    let (visibility, rest) = rest.split_once("// BEGIN COMPUTE").unwrap();
    let (compute, camera) = rest.split_once("// BEGIN CAMERA").unwrap();
    [
        format!("const UV_CELLS = {CELLS}u;\nconst UV_WORDS = {WORDS}u;\n{common}"),
        visibility.to_owned(),
        compute.to_owned(),
        camera.to_owned(),
    ]
}

// Share the guarded map family with the producer, not its view-dependent
// tangent frame, finish, parallax, virtual page choice or lighting.
pub(super) const SUPPORTED: &str = r#"
fn uv0_supported(m: Material) -> bool {
    return m.flags == F_UV0_MAPS && m.base.a == 1. && m.layer >= 0 &&
        m.emissive.w >= 0. && m.params.w >= 0.;
}
"#;

const SAMPLES: &str = r#"alb = textureSampleGrad(kit_albedo, kit_sampler, uv_base, m.layer, uv0_dx, uv0_dy);
            orm = textureSampleGrad(kit_orm, kit_sampler, uv_base, m.layer, uv0_dx, uv0_dy);
            bump = textureSampleGrad(kit_normal, kit_sampler, uv_base, m.layer, uv0_dx, uv0_dy).xyz * 2.0 - 1.0;"#;

/// Use the same resident/virtual table and bias selected by the actual
/// camera shader. An unfamiliar shader shape cannot opt in by accident.
pub(super) fn visibility(city: &str, raw: &str) -> Option<String> {
    if !city.contains(SAMPLES) {
        return None;
    }
    let scale = if city.contains("let uv0_dx = scan_dx * gs_u0;") {
        "taau_grad_scale()"
    } else if city.contains("let uv0_dx = scan_dx;") {
        "1."
    } else {
        return None;
    };
    let lookup = city
        .lines()
        .map(str::trim)
        .find(|s| s.starts_with("let uv4k = ") && s.ends_with("[in.material * 4u];"))?;
    let masked = city.contains("let park_aaa_discard = alb.a < m.base.a;");
    let mut src = if masked {
        // Keep the cutout's existing sampling policy, sharing its exact
        // derivative pair with the handoff on write_id/write_visibility.
        let src = cutout::source(city, raw)?;
        let declaration = format!(
            "fn nanite_covered(in: RasterVertex) -> bool {{\n    let dx = dpdx(in.ft) * {scale};\n    let dy = dpdy(in.ft) * {scale};"
        );
        if !src.contains(&declaration) {
            return None;
        }
        src.replace(&declaration, "fn nanite_covered(in: RasterVertex, dx: vec2f, dy: vec2f) -> bool {")
            .replace("if (!nanite_covered(in))", &format!("let dx_uv = dpdx(in.ft) * {scale};\n    let dy_uv = dpdy(in.ft) * {scale};\n    if (!nanite_covered(in, dx_uv, dy_uv))"))
    } else {
        let raster = raw.strip_prefix("enable primitive_index;\n")?.replace(
            "struct RasterVertex {",
            "struct RasterVertex {\n    @location(3) @interpolate(flat) material: u32,\n    @location(7) ft: vec2f,",
        );
        format!("enable primitive_index;\n{city}\n{raster}")
    };
    let [common, capture, _, _] = parts();
    let capture = capture.replace("// RESIDENT LOOKUP", lookup);
    let (entry, store) = if raw.contains("fn write_id(") {
        ("write_id", "atomicMax(&vis_buffer32[offset], pixel.x);")
    } else {
        (
            "write_visibility",
            "atomicMax(&vis_buffer64[nanite_pixel_address(in.clip)],",
        )
    };
    let start = src.find(&format!("fn {entry}("))?;
    let first = start + src[start..].find('{')? + 1;
    let write = first + src[first..].find(store)?;
    src.insert_str(write, "uv0_capture(in, pixel.x, dx_uv, dy_uv);\n    ");
    if !masked {
        src.insert_str(
            first,
            &format!(
                "\n    let dx_uv = dpdx(in.ft) * {scale};\n    let dy_uv = dpdy(in.ft) * {scale};"
            ),
        );
    }
    Some(format!("{src}\n{common}\n{SUPPORTED}\n{capture}"))
}

pub(super) fn compute(src: String) -> String {
    let [common, _, resolve, _] = parts();
    let src = src.replace("// RESOLVE UV0", "uv0_resolve(at, hit.x, material);");
    format!("{src}\n{common}\n{resolve}")
}

pub(super) fn camera(src: String, diagnostics: bool) -> String {
    if !src.contains(SAMPLES) {
        return src;
    }
    let [common, _, _, camera] = parts();
    let receipt = if diagnostics {
        r#"if (nanite_other_base != 0u && (atomicLoad(&nanite_feedback[2]) & 3u) == 3u) {
                nanite_factor_result = maps.state << 25u;
            }"#
    } else {
        ""
    };
    let branch = format!(
        r#"let maps = nanite_maps(in.clip.xy, in.object, in.material, m, uv_base, uv0_dx, uv0_dy);
            {receipt}
            if (maps.state == 1u) {{
                alb = maps.albedo;
                orm = maps.orm;
                bump = maps.normal * 2.0 - 1.0;
            }} else {{
                {SAMPLES}
            }}"#
    );
    let src = src.replacen(SAMPLES, &branch, 1);
    format!("{src}\n{common}\n{SUPPORTED}\n{camera}")
}

pub(super) fn bind(
    d: &wgpu::Device,
    mark: &wgpu::ComputePipeline,
    maps: &[wgpu::Texture; 3],
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let views = maps.each_ref().map(crate::array_view);
    let entries = [0, 1, 2, 3].map(|binding| wgpu::BindGroupEntry {
        binding,
        resource: if binding == 3 {
            wgpu::BindingResource::Sampler(sampler)
        } else {
            wgpu::BindingResource::TextureView(&views[binding as usize])
        },
    });
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Nanite resident camera maps"),
        layout: &mark.get_bind_group_layout(1),
        entries: &entries,
    })
}

#[cfg(test)]
mod tests;
