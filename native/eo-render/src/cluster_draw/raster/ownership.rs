//! The ordinary material shaders already interpolate the required surface
//! attributes. Restrict their fragments to the winning primitive without
//! changing the city's vertex format, object ID or G-buffer attachments.
use wgpu::{BindGroup, BindGroupLayout, Buffer, BufferUsages as Usage, Device};

pub(in crate::cluster_draw) struct Ownership {
    pub(in crate::cluster_draw) data: Buffer,
    pub(in crate::cluster_draw) object_count: u32,
    pub(in crate::cluster_draw) layout: BindGroupLayout,
    pub(in crate::cluster_draw) empty: BindGroup,
    pub(super) disabled: Buffer,
    paint_start: u64,
    pub(super) factors: bool,
    pub(super) uv_start: u32,
}

impl Ownership {
    #[cfg(test)]
    pub(super) fn new(d: &Device, object_count: u32, face_end: u32, slots: u32) -> Option<Self> {
        Self::for_camera(d, object_count, face_end, slots, false)
    }

    pub(super) fn for_camera(d: &Device, object_count: u32, face_end: u32, slots: u32, maps: bool) -> Option<Self> {
        // Four eligibility words per slot, 256 shared linear channels and
        // the feedback pointer follow the compacted face keys.
        let words = face_end
            .checked_add(slots.checked_mul(4)?)?
            .checked_add(257)?;
        let limits = d.limits();
        // The optional model path fits eight f32s per slot ahead of the
        // existing masks. Keep the regular paint route on smaller adapters.
        let factor_bytes = 4 * (u64::from(words) + 8 * u64::from(slots));
        let factors = slots < (1 << 19)
            && limits.max_storage_buffers_per_shader_stage >= 12
            && limits.max_bindings_per_bind_group >= 17
            && factor_bytes
                <= limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size);
        let size = if factors {
            factor_bytes
        } else {
            4 * u64::from(words)
        };
        if size
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || limits.max_storage_buffers_per_shader_stage < 10
        {
            return None;
        }
        // The clear spans only UV claims and existing paint tags. Offsets
        // into the original face and model ranges are never relocated.
        let paint_start = size - 4 * (u64::from(slots) * 4 + 257);
        let uv_start = if factors && maps && super::uv0::supported(&limits, slots, size) {
            (paint_start / 4) as u32
        } else { 0 };
        let size = size + if uv_start == 0 { 0 } else { super::uv0::BYTES };
        let data = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite shaded face ownership"),
            size,
            usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite camera visibility"),
            entries: &[0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding != 2,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        // A zero object count bypasses visibility in previews, on a
        // disabled view, and when an unsupported extent is requested.
        let zero = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite unfiltered city draw"),
            size: 8,
            usage: Usage::STORAGE,
            mapped_at_creation: false,
        });
        // The one-word binding disables fragment accounting. Bind a
        // distinct resource so the writable slot cannot alias a reader.
        let disabled = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite paint counters disabled"),
            size: 4,
            usage: Usage::STORAGE,
            mapped_at_creation: false,
        });
        let empty = bindings(d, &layout, &zero, &zero, &disabled);
        Some(Self {
            data,
            object_count,
            layout,
            empty,
            disabled,
            // Only the cleared slot tags can publish a surface. Its eight
            // words are overwritten on a hit, so never clear them twice.
            paint_start: paint_start + if uv_start == 0 { 0 } else { super::uv0::PAYLOAD },
            uv_start,
            factors,
        })
    }

    pub(super) fn bind(&self, d: &Device, pixels: &Buffer, feedback: Option<&Buffer>) -> BindGroup {
        bindings(
            d,
            &self.layout,
            pixels,
            &self.data,
            feedback.unwrap_or(&self.disabled),
        )
    }

    pub(super) fn clear(&self, enc: &mut wgpu::CommandEncoder) {
        // Face keys are rewritten before a draw publishes them. Reset only
        // their object pointers and paint state once for the whole camera.
        enc.clear_buffer(&self.data, 0, Some(4 * (2 + u64::from(self.object_count))));
        enc.clear_buffer(&self.data, self.paint_start, None);
    }
}

fn bindings(
    d: &Device,
    layout: &BindGroupLayout,
    pixels: &Buffer,
    owners: &Buffer,
    feedback: &Buffer,
) -> BindGroup {
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Nanite camera ownership"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: pixels.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: owners.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: feedback.as_entire_binding(),
            },
        ],
    })
}

/// Only opaque camera entry points consume the extra bind group. Blend,
/// shadow, probe and non-Nanite source variants remain unchanged.
pub(crate) fn source(src: String) -> String {
    owned_source(src, false)
}

/// Only the original material draw can report paint consumption. A
/// replay or a split writer may process the same winners a second time.
/// Read-only VT entry points must have no static storage writes either.
pub(crate) fn camera_source(src: String) -> String {
    owned_source(src, camera_accounting())
}

pub(crate) fn camera_accounting() -> bool {
    !crate::city_probe::enabled() && !crate::virtual_texture::visible::on()
}

/// The bin draw already selected its face with bin_owns. Only join
/// that face to the original compacted draw for paint and attribution.
/// The face pass, split writers and old-light replays cannot earn credit.
pub(crate) fn bin_source(src: String) -> String {
    material_source(src, true, true)
}

/// The culler routes every kit object to GENERAL or GLASS. A mask-only
/// SPECIAL list can reuse CITY_ALL shader text, so use the actual list
/// here. Neither the camera nor a replay needs kit state in this class.
pub(crate) fn class_source(mut src: String, class: u32) -> String {
    if class != crate::look::CITY_SPECIAL {
        return source(src);
    }
    guard_entries(&mut src);
    let (guard, _) = ownership_parts();
    format!("enable primitive_index;\n{src}\n{guard}")
}

fn ownership_parts() -> (&'static str, &'static str) {
    crate::wgsl!("ownership.wgsl")
        .split_once("// BEGIN KIT PAINT")
        .expect("kit paint section")
}

fn guard_entries(src: &mut String) {
    for entry in ["fs", "fs_ids", "fs_rtg"] {
        let pattern = format!("@fragment\nfn {entry}(in: VOut)");
        let Some(start) = src.find(&pattern) else {
            assert!(
                !src.contains(&format!("fn {entry}(")),
                "unexpected {entry} signature"
            );
            continue;
        };
        let body = start + src[start..].find('{').expect("fragment body") + 1;
        src.insert_str(
            body,
            "\n    if (!nanite_owns_fragment(in.object, triangle, in.clip.xy)) { discard; }",
        );
        src.replace_range(
            start..start + pattern.len(),
            &format!("@fragment\nfn {entry}(in: VOut, @builtin(primitive_index) triangle: u32)"),
        );
    }
}

fn owned_source(mut src: String, paint_counts: bool) -> String {
    guard_entries(&mut src);
    material_source(src, paint_counts, false)
}

fn material_source(src: String, paint_counts: bool, binned: bool) -> String {
    // Keep the ordinary expression in unguarded shaders. The optional kit
    // paint branch can be absent from specialized material variants.
    // Sign paint comes from its field. Never evaluate the encoded UV
    // bytes as a kit paint before overwriting them in the sign branch.
    let src = src.replace(
        "if (kit_object) {\n        vcol = pow(in.color, vec3<f32>(2.2));",
        "if (kit_object && !sgn_on) {\n        vcol = pow(in.color, vec3<f32>(2.2));",
    );
    let src = src.replace(
        "vcol = pow(in.color, vec3<f32>(2.2));",
        "let resolved_kit_paint = nanite_kit_paint(in.color); vcol = resolved_kit_paint.rgb;",
    );
    // A lettered face's RGB carries glyph coordinates. Always pass the
    // actual field color to the same exact-input lookup and fallback.
    let src = src.replacen(
        "vcol = pow(SGN_FIELDS[min(sgn.field, SGN_FIELD_COUNT - 1u)] / 255.0, vec3<f32>(2.2));",
        "let field_color = SGN_FIELDS[min(sgn.field, SGN_FIELD_COUNT - 1u)] / 255.0;
        let field_paint = nanite_kit_paint(field_color); vcol = field_paint.rgb;",
        1,
    );
    let (guard, shader) = ownership_parts();
    let (head, tail) = guard.split_once("// STORE KIT SLOT").expect("kit slot");
    let (begin, rest) = shader
        .split_once("// BEGIN PAINT FEEDBACK")
        .expect("paint accounting");
    let (account, end) = rest
        .split_once("// END PAINT FEEDBACK")
        .expect("paint accounting");
    let (end, flat) = end.split_once("// BEGIN FLAT READ").expect("flat factors");
    let (src, flat) = factor_source(src, paint_counts, flat);
    let src = super::uv0::camera(src, paint_counts);
    let account = if paint_counts { account } else { "" };
    // Wrap the single shared entry to cover every material return, including
    // specialized early returns and the RT G-buffer. Replays stay read-only.
    let signature = "fn shade(in: VOut) -> vec4<f32> {";
    let src = if paint_counts && src.contains(signature) {
        let mut original = src.replacen(
            signature,
            "fn nanite_shade_original(in: VOut) -> vec4<f32> {",
            1,
        );
        original = original.replace(
            "vcol = resolved_kit_paint.rgb;",
            "vcol = resolved_kit_paint.rgb; nanite_compare_paint(in.color, resolved_kit_paint);",
        );
        original = original.replacen(
            "vcol = field_paint.rgb;",
            "vcol = field_paint.rgb; nanite_compare_paint(field_color, field_paint);",
            1,
        );
        original.push_str("\nfn shade(in: VOut) -> vec4<f32> {");
        if binned {
            // bin_owns already accepted this pixel. A stale source key
            // must not suppress its color or receive completion credit.
            original.push_str(
                r#"
    if (!nanite_owns_fragment(in.object, in.bin_triangle, in.clip.xy)) {
        nanite_paint_key = 0u;
    }"#,
            );
        }
        original.push_str(
            r#"
    nanite_begin_kit(in.clip.xy);
    let result = nanite_shade_original(in);
    nanite_finish_kit();
    return result;
}
"#,
        );
        original
    } else {
        src
    };
    let owners = format!("{head}nanite_paint_key = hit.x;{tail}{begin}{account}{end}{flat}");
    if binned {
        // Group 2 holds the bin index and vertex stream.
        let owners = owners.replace("@group(2)", "@group(3)");
        format!("{src}\n{owners}")
    } else {
        format!("enable primitive_index;\n{src}\n{owners}")
    }
}

// Install both halves or neither. Synthetic visibility tests, shader
// specializations and hot edits can omit the regular model branch.
fn factor_source(src: String, diagnostics: bool, helper: &str) -> (String, &str) {
    const NORMAL: &str = "if (dot(n_in, n_in) > 0.25) {\n        n = factor_normal(n_in);\n    }";
    const INIT: &str = "s = factor_surface(m, n);";
    if !src.contains(NORMAL) || !src.contains(INIT) {
        return (src, "");
    }
    let src = src.replacen(
        NORMAL,
        r#"
    var model_factor = Surface();
    if (nanite_paint_key != 0u && objects[in.object].kind == 4u) {
        model_factor = nanite_flat(in.object, in.material, m, n_in, in.aux.y);
    }
    if (model_factor.alpha == 1.) {
        n = model_factor.n;
    } else if (dot(n_in, n_in) > 0.25) {
        n = factor_normal(n_in);
    }"#,
        1,
    );
    // A stamp represents consumption only on original material returns.
    // Validate normalization on measured receivers, never on normal draws.
    let receipt = if diagnostics {
        r#"
        if (nanite_other_base != 0u && (atomicLoad(&nanite_feedback[2]) & 1u) != 0u) {
            let same = all(bitcast<vec3u>(model_factor.n) == bitcast<vec3u>(factor_normal(n_in)));
            nanite_factor_result = select(0x18000000u, 0x10000000u, same);
        }"#
    } else {
        ""
    };
    let init = format!(
        r#"if (model_factor.alpha == 1.) {{
        s = model_factor;
        s.n = n;{receipt}
    }} else {{
        {INIT}
    }}"#
    );
    (src.replacen(INIT, &init, 1), helper)
}
