//! The hardware visibility pass uses the same projected UV0, albedo layer,
//! sampling gradients and alpha threshold as the camera's material pass.
//! Both 32-bit reductions must skip a hole before touching either atomic.

pub(super) const HARDWARE_ONLY: u32 = 1 << 31;

pub(super) fn source(city: &str, raster: &str) -> Option<String> {
    if !city.contains("let park_aaa_discard = alb.a < m.base.a;") {
        return None;
    }
    let scale = if city.contains("let uv0_dx = scan_dx * gs_u0;") {
        "taau_grad_scale()"
    } else if city.contains("let uv0_dx = scan_dx;") {
        "1."
    } else {
        return None;
    };
    // The city shader has already selected its resident or virtual table.
    // Reuse that lookup so visibility cannot bind a different material path.
    let lookup = city
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("let uv4k = ") && line.ends_with("[in.material * 4u];"))?;
    let raster = raster
        .strip_prefix("enable primitive_index;\n")?
        .replace(
            "struct RasterVertex {",
            r#"struct RasterVertex {
    @location(3) @interpolate(flat) material: u32,
    @location(7) ft: vec2f,"#,
        )
        .replace(
            "let pixel = nanite_visibility_pixel",
            "if (!nanite_covered(in)) { discard; }\n    let pixel = nanite_visibility_pixel",
        );
    // Reuse the real city module to keep the atlas indirection, texture
    // streaming and virtual-texture sampling identical on both draws.
    Some(format!(
        r#"enable primitive_index;
{city}
{raster}
fn nanite_covered(in: RasterVertex) -> bool {{
    let dx = dpdx(in.ft) * {scale};
    let dy = dpdy(in.ft) * {scale};
    let m = materials[in.material];
    if (m.flags != (F_UV0_MAPS | F_ALPHA_MASK)) {{ return true; }}
    {lookup}
    if (cc0_on(CC0_RUN_ON) && uv4k.w > 0.5 && uv4k.x >= 0.0) {{
        return cc0_sample_albedo(in.ft, i32(uv4k.x + 0.5), dx, dy).a >= m.base.a;
    }}
    return textureSampleGrad(kit_albedo, kit_sampler, in.ft, m.layer, dx, dy).a >= m.base.a;
}}
"#
    ))
}

#[cfg(test)]
mod tests;
