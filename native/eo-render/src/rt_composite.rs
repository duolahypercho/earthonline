//! The ray-traced passes' thin G-buffer and their deferred composite (stage
//! R2, shared by `--rt-gi`, `--rt-reflect`, `--glass-rt`, and `--rt-shadows`).
//!
//! With any option the city's opaque pass writes, beside its colour, what
//! the rig's terms contributed and what they were multiplied by
//! (rt_gi_use.wgsl; the hook in look_light.wgsl records it, the colour is
//! the frame without the options): the indirect diffuse (`GSlot::A`, `B`),
//! the vertex/bowed normal and coverage (`N`), the environment reflection
//! (`C`, `D`), and the unshadowed direct sun + raster shadow visibility (`K`).
//! The traces read the normal and the specular lobe; this pass adds the
//! difference between the traced and the rig's terms in the same frame
//! (rt_composite.wgsl), then the rest of the city pass (the far layer,
//! trees, props, agents, the far shore, the sky, the glass) draws over it
//! (lib.rs).
//!
//! The G-buffer holds only what the options use (`gbuffer_layout`); without
//! any, the shader text, the layouts and every pass are as before.

use crate::lighting;
use crate::virtual_texture::visible;

pub(crate) mod receiver_counts;

/// A G-buffer value (rt_gi_use.wgsl): `A` the indirect diffuse added and the
/// environment's class; `B` what multiplies an irradiance, the screen-space
/// visibility; `N` the vertex/bowed normal, coverage; `C` the environment
/// reflection added, the roughness; `D` what multiplies a reflected radiance,
/// the environment's class; `K` (`--rt-shadows`) the unshadowed direct sun
/// diffuse + specular contribution and the applied raster shadow visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GSlot {
    A,
    B,
    N,
    C,
    D,
    K,
}

impl GSlot {
    fn name(self) -> &'static str {
        match self {
            GSlot::A => "a",
            GSlot::B => "b",
            GSlot::N => "n",
            GSlot::C => "c",
            GSlot::D => "d",
            GSlot::K => "k",
        }
    }
}

/// The G-buffer's targets in attachment order (after the colour): the
/// diffuse light's A, B; the normal N with any RT pass; the reflection's C, D;
/// the primary sun shadow's K (`Rgba16Float`, omitted when `shadows == false`).
/// With all three enabled, total MRT cost is HDR (8) + A (8) + B (8) + N (4) +
/// C (8) + D (8) + K (8) = 52 B/px <= 64 B/px Apple TBDR tile-memory budget
/// across 7 <= 8 color attachments.
pub fn gbuffer_layout(gi: bool, refl: bool, shadows: bool) -> Vec<(GSlot, wgpu::TextureFormat)> {
    gbuffer_layout_for(gi, refl, shadows, false)
}

/// Same as [`gbuffer_layout`], using compact 4 B/px `Rgb10a2Unorm` + `Rgba8Unorm`
/// targets for `GSlot::A` and `GSlot::B` when standalone `--radiance-cache` runs
/// without `--rt-gi` (`rc_only_compact == true`, halving diffuse G-buffer MRT bandwidth
/// from 16 B/px to 8 B/px with 10-bit HDR channels (optional logarithmic encoding) on A and
/// 3x UNORM8 albedo/PI precision on B; both formats are universally renderable in core wgpu).
pub fn gbuffer_layout_for(gi: bool, refl: bool, shadows: bool, rc_only_compact: bool) -> Vec<(GSlot, wgpu::TextureFormat)> {
    gbuffer_layout_full(gi, refl, shadows, rc_only_compact, false)
}

/// Compact 4 B/px `GSlot::A` (`Rgb10a2Unorm`) + `GSlot::B` (`Rgba8Unorm`) diffuse G-buffer.
/// Enabled for standalone `--radiance-cache` (`!gi`) AND for `--path-trace` / `--realtime-pt`
/// when `GSlot::D` (which carries `env_i * 0.25`) is present, keeping `--realtime-pt` strictly
/// at 40 B/px across 7 attachments (identical MRT bandwidth to `--play-look`).
pub fn compact_diffuse_gbuf(gi: bool, refl: bool, sf: crate::look::ShaderFeatures) -> bool {
    let rc_only = !gi && !sf.pt_restir_di && (sf.radiance_cache || sf.restir_di);
    let pt_compact = sf.path_trace && refl;
    rc_only || pt_compact
}

/// Full G-buffer layout; `--pt-restir-di` skips clustered direct local lights inside its coverage
/// directly in `look_light.wgsl` and reads `f0` from `GSlot::D`, needing zero extra MRT slots.
pub fn gbuffer_layout_full(gi: bool, refl: bool, shadows: bool, compact_ab: bool, pt_restir_di: bool) -> Vec<(GSlot, wgpu::TextureFormat)> {
    let f16 = wgpu::TextureFormat::Rgba16Float;
    let mut v = vec![];
    if gi {
        if compact_ab {
            v.push((GSlot::A, wgpu::TextureFormat::Rgb10a2Unorm));
            v.push((GSlot::B, wgpu::TextureFormat::Rgba8Unorm));
        } else {
            v.push((GSlot::A, f16));
            v.push((GSlot::B, f16));
        }
    }
    if gi || refl || shadows || pt_restir_di {
        v.push((GSlot::N, wgpu::TextureFormat::Rgb10a2Unorm));
    }
    if refl || pt_restir_di {
        v.push((GSlot::C, f16));
        // `D` carries Fresnel weight `[0..1]` in RGB and `env_i * 0.25` `[0..1]` in A;
        // `Rgba8Unorm` (4 B/px) keeps `--play-look` and `--realtime-pt` strictly at 40 B/px
        // (and 32 B/px without GI) across 7 attachments.
        v.push((GSlot::D, wgpu::TextureFormat::Rgba8Unorm));
    }
    if shadows {
        v.push((GSlot::K, f16));
    }
    v
}

/// The comment in look_light.wgsl the hook replaces.
pub const HOOK_MARKER: &str = "    // RT_GI_HOOK";

/// The hook look_light.wgsl gets with an option (before its return): the
/// G-buffer's values (rt_gi_use.wgsl) as they reach the colour: after the
/// glass's and the car paint's coats (their base attenuation, as their
/// blocks above apply it) and the fog; a thin pane's colour has no diffuse
/// and its reflection is not under its coat. The colour is not touched.
const HOOK: &str = r#"    // (`--rt-gi`, `--rt-reflect`, `--rt-shadows`; rt_composite.rs) the thin G-buffer
    // (rt_gi_use.wgsl): the indirect diffuse, environment reflection, and direct sun
    // contribution as they reach the colour, what multiplies them on their way there,
    // the environment's class, the screen-space visibility, the roughness, the normal.
    // Never in the probe pass, nor under the radiance probe (`EO_LOOK_DEBUG` >= 10:
    // the composite then discards the zeroed texels and leaves the probe's term alone).
    if (frame.copy_step.z < 0.5 && look.ao_params.z < 9.5) {
        let rg_fv = 0.04 + 0.96 * pow(1.0 - max(dot(ng, v), 1e-4), 5.0);
        var rg_keep = 1.0 - fog;
        if (glass && m.emissive.w > 0.0) {
            rg_keep = rg_keep * (1.0 - m.emissive.w * rg_fv);
        }
        if (coat_on) {
// sf:PHYSICAL_MATERIALS+
            rg_keep *= 1. - sky_coat * finish_coat_fresnel;
// sf:PHYSICAL_MATERIALS-
            rg_keep = rg_keep * (1.0 - sky_coat * rg_fv);
// sf:end
        }
        var rg_keep_s = rg_keep;
        let rg_thin = glass && (m.flags & F_THIN_GLASS) != 0u;
        if (rg_thin) {
            rg_keep = 0.0;
            rg_keep_s = 1.0 - fog;
        }
        let rg_cc_ind = select(lk_cc_ind * (1.0 - fog), vec3<f32>(0.0), rg_thin);
        let rg_cc_w = select(lk_cc_w * (1.0 - fog), vec3<f32>(0.0), rg_thin);
// sf:PHYSICAL_MATERIALS+
        if (finish_trace_coat) { rg_keep_s = 0.; }
        let rg_rough = select(lk_rt_rough, min(lk_rt_rough, lk_cc_r), finish_trace_coat || (!rg_thin && glass && m.emissive.w > 0.));
// sf:PHYSICAL_MATERIALS-
        let rg_rough = select(min(lk_rt_rough, lk_cc_r), lk_rt_rough, rg_thin || !(glass && m.emissive.w > 0.0));
// sf:end
        var rg_gl_skip = false;
// sf:GARAGE_LIGHTS+
        // (`--garage-enclosure`) covered garage interiors are not sealed in the simplified far RT
        // BVH (`kit_near: false`): skip RT reflection/GI replacement inside covered decks (`gl_e < 0.99`)
        // so pipes, conduits, bollards and lift doors never receive unoccluded `hit_sky` noon sky.
        rg_gl_skip = GL_ENCLOSURE && gl_e < 0.99;
// sf:end
// sf:SUPERMARKET+
        // (`--gas-station`) enclosed wet car-wash tunnel concrete & ceramic tile (`F_WET_SURFACE`)
        // are not sealed in the far RT BVH: preserve real-time screen-space reflections, wet-floor
        // puddle runway, and enclosed tunnel chiaroscuro.
        rg_gl_skip = rg_gl_skip || gs_wet_tun;
// sf:end
        rtg_a = vec4<f32>(select((indirect_d + bounce) * rg_keep, vec3<f32>(0.0), rg_gl_skip), env_i);
// sf:SURFACE_LIGHTING+
        rtg_b = vec4<f32>(select(indirect_response / LK_PI * s.ao * rg_keep, vec3<f32>(0.0), rg_gl_skip), ao4.a);
// sf:SURFACE_LIGHTING-
        rtg_b = vec4<f32>(select(diffuse / LK_PI * diffuse_share * s.ao * rg_keep, vec3<f32>(0.0), rg_gl_skip), ao4.a);
// sf:end
        rtg_n = vec4<f32>(normalize(lk_rt_n) * 0.5 + 0.5, select(0.67, 1.0, lk_rt_is_glass));
// sf:PANE_BITS+
        if (lk_rt_is_glass) { rtg_n = vec4<f32>(lk_pane_pack(normalize(lk_rt_n)), 1.0); }
// sf:end
// sf:PHYSICAL_MATERIALS+
        // D.rgb is the reflection response. A zero response keeps the existing
        // environment without altering the lobe width used by other passes.
        rtg_c = vec4f(select(indirect_s * rg_keep_s + rg_cc_ind, vec3f(0.), rg_gl_skip), rg_rough);
// sf:PHYSICAL_MATERIALS-
        rtg_c = vec4<f32>(select(indirect_s * rg_keep_s + rg_cc_ind, vec3<f32>(0.0), rg_gl_skip), select(rg_rough, 1.0, rg_gl_skip));
// sf:end
// sf:LAKE_REFLECTIONS+
        // C is RGBA16F. Its roughness magnitude still drives the lobe, and
        // the sign lets the resolve distinguish lake water from a wet bank.
        if (lake && !rg_gl_skip) { rtg_c.a = -rg_rough; }
// sf:end
        rtg_d = vec4<f32>(select(lk_rt_fss * rg_keep_s + rg_cc_w, vec3<f32>(0.0), rg_gl_skip), clamp(env_i * 0.25, 0.0, 1.0));
// sf:PHYSICAL_MATERIALS+
        // Match the subtracted environment and added response, including
        // partially metallic texels. Never attenuate roughness or intensity.
        if (!lk_rt_is_glass) {
            let coverage = select(finish_ray_weight, 0., finish_skip_ray);
            rtg_c = vec4f(rtg_c.rgb * coverage, rtg_c.a);
            rtg_d = vec4f(rtg_d.rgb * coverage, rtg_d.a);
        }
// sf:end
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
        // A 10-bit normal step moves the reflected bank by several pixels.
        // Freshwater Fresnel is scalar. Keep it in D.r and the environment
        // scale in D.a, using the two redundant channels for the signed
        // sub-texel XZ residual. N keeps the normal for GI and shadows.
        if (rtg_c.a < 0.0) {
            let scaled = rtg_n.xz * 1023.0;
            let coarse = round(scaled);
            rtg_n.x = coarse.x / 1023.0;
            rtg_n.z = coarse.y / 1023.0;
            rtg_d = vec4f(rtg_d.r, (scaled - coarse) + 0.5, rtg_d.a);
        }
// sf:end
// sf:RT_SHADOWS+
        rtg_k = lk_rt_k;
// sf:end
        // The replacement subtracts exactly the share in the raster.
        // Scale both the old contribution and the incoming response.
        // Alpha carries visibility, roughness or an environment scale.
        if (lk_portal_weight < 1.0) {
            rtg_a = lk_portal_response(rtg_a, lk_portal_weight);
            rtg_b = lk_portal_response(rtg_b, lk_portal_weight);
            rtg_c = lk_portal_response(rtg_c, lk_portal_weight);
            rtg_d = lk_portal_response(rtg_d, lk_portal_weight);
// sf:RT_SHADOWS+
            rtg_k = lk_portal_response(rtg_k, lk_portal_weight);
// sf:end
        }
    }"#;

/// look_light.wgsl with the hook spliced in (an option on) or as it is.
pub fn splice_look_light(src: &str, on: bool) -> String {
    if !on {
        return src.to_string();
    }
    assert!(src.contains(HOOK_MARKER), "look_light.wgsl lost its RT_GI_HOOK marker");
    crate::coat_ledger::look_light(src.replace(HOOK_MARKER, &crate::thin_cloth::hook(crate::rooms_reflect_rooms::hook(HOOK).into_owned())))
}

/// The city shader's G-buffer values and `fs_rtg` writing those the options
/// use (appended with an option).
pub fn use_wgsl(gi: bool, refl: bool, shadows: bool) -> String {
    use_wgsl_with_local(gi, refl, shadows, false)
}

/// Same as [`use_wgsl`], activating `rtg_di_active` in `fs_rtg` when `--pt-restir-di` is compiled in.
pub fn use_wgsl_with_local(gi: bool, refl: bool, shadows: bool, pt_restir_di: bool) -> String {
    output_wgsl(gi, refl, shadows, pt_restir_di, "VOut", "shade(in)", true)
}

/// Opaque secondary draw lists can write the city's buffers in the same pass.
/// The layout belongs to the view, even when a particular shader omits a lobe.
pub(crate) fn receivers_enabled() -> bool {
    let f = crate::look::shader_features();
    // A/B/N already carry diffuse response and the surface normal when
    // only direct lighting is enabled. C/D belong to traced reflections.
    f.physical_materials && (f.rt_reflect || f.glass_rt || f.path_trace
        || (f.restir_di && !f.pt_restir_di))
}

pub(crate) fn receiver_targets() -> Vec<Option<wgpu::ColorTargetState>> {
    let f = crate::look::shader_features();
    let (gi, refl) = receiver_lobes(f);
    let cache = f.radiance_cache || f.restir_di;
    let layout = gbuffer_layout_full(gi || cache, refl, f.rt_shadows, compact_diffuse_gbuf(gi, refl, f), f.pt_restir_di);
    std::iter::once(crate::look::HDR_FORMAT)
        .chain(layout.into_iter().map(|(_, format)| format))
        .chain(visible::on().then_some(visible::FORMAT))
        .map(|format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL }))
        .collect()
}

/// A finished opaque receiver as its pass draws it (`receiver_targets`).
pub(crate) fn finish_receiver(src: String) -> String {
    if visible::on() { visible::source(src) } else { src }
}

pub(crate) fn receiver_source(src: &str, input: &str, shade: &str) -> String {
    // Agents specialize their own lamp loop after the shared hook.
    receiver_source_with_lamps(src, input, shade, false)
}

pub(crate) fn receiver_source_with_lamps(src: &str, input: &str, shade: &str, clustered: bool) -> String {
    // Keep the original forward shadow on props and vehicles. Their shaders
    // do not include the city-only direct sun, transmission or lake outputs.
    let mask = crate::look::ShaderFeatures {
        supermarket: false,
        rt_shadows: false,
        clear_water: false,
        water_waves: false,
        ..crate::look::shader_features()
    };
    let hook = crate::look::with_shader_features(mask, || crate::look::sf_select(&crate::rooms_reflect_rooms::receiver_hook(src, HOOK)));
    assert!(src.contains(HOOK_MARKER), "receiver is missing the shared lighting hook");
    let f = crate::look::shader_features();
    let (gi, refl) = receiver_lobes(f);
    let mut src = src.replace(HOOK_MARKER, &hook);
    // A direct-light-only receiver still owns its forward reflections.
    if refl {
        src = src
            .replacen("const LK_RT_OPAQUE_REFL: bool = false;", "const LK_RT_OPAQUE_REFL: bool = true;", 1)
            .replacen("const LK_FRAG_SSR_COMPLEX: bool = true;", "const LK_FRAG_SSR_COMPLEX: bool = false;", 1)
            .replacen("const LK_FRAG_SSR_ANY: bool = true;", "const LK_FRAG_SSR_ANY: bool = false;", 1);
    }
    src.push_str(&crate::look::sf_select(&output_wgsl(gi, refl, f.rt_shadows, f.pt_restir_di, input, shade, clustered)));
    if f.restir_di && !f.pt_restir_di && f.rt_shadows && crate::restir_di::evidence::enabled() {
        src = receiver_counts::tag_receiver(src, clustered);
    }
    if crate::light_samples::clustered::supported_view() {
        src = clustered_receiver_source(src, input, clustered);
    }
    finish_receiver(src)
}

fn clustered_receiver_source(src: String, input: &str, clustered: bool) -> String {
    // Car wear adds primitive and barycentric builtins after the AgOut
    // parameter. They select the surface without changing its receiver class.
    if clustered {
        crate::light_samples::clustered::instrument(src, 2)
    } else if input.split(',').next() == Some("AgOut") {
        crate::light_samples::clustered::instrument(src, 3)
    } else {
        src
    }
}

fn receiver_lobes(f: crate::look::ShaderFeatures) -> (bool, bool) {
    let traced = f.path_trace || f.pt_restir_di;
    (f.rt_gi || traced, ((f.rt_reflect || f.glass_rt) && !f.pt_specular) || traced)
}

pub(crate) fn receiver_wgsl(input: &str, shade: &str) -> String {
    let f = crate::look::shader_features();
    let (gi, refl) = receiver_lobes(f);
    output_wgsl(gi, refl, f.rt_shadows, f.pt_restir_di, input, shade, false)
}

fn output_wgsl(gi: bool, refl: bool, shadows: bool, pt_restir_di: bool, input: &str, shade: &str, clustered: bool) -> String {
    let sf = crate::look::shader_features();
    let compact_ab = compact_diffuse_gbuf(gi, refl || pt_restir_di, sf);
    let gi_eff = gi || sf.radiance_cache || sf.restir_di;
    let layout = gbuffer_layout_full(gi_eff, refl, shadows, compact_ab, pt_restir_di);
    let mut s = String::from(crate::wgsl!("rt_gi_use.wgsl"));
    if compact_ab {
        s.push_str("\n");
        s.push_str(crate::wgsl!("cache_precision.wgsl"));
    }
    s += "\n// generated by rt_composite.rs `use_wgsl`: the city's opaque pipeline with the\n// option (lib.rs `opaque_rt_pipeline`), `fs` and the G-buffer (zero where\n// `look_light` is not reached: a tunnel bore's own light; the composite leaves those).\nstruct RtgOut {\n    @location(0) color: vec4<f32>,\n";
    for (k, (slot, _)) in layout.iter().enumerate() {
        s += &format!("    @location({}) {}: vec4<f32>,\n", k + 1, slot.name());
    }
    s += "};\n\nfn rtg_init() {\n    rtg_a = vec4f(0.);\n    rtg_b = vec4f(0.);\n    rtg_n = vec4f(0.);\n    rtg_c = vec4f(0.);\n    rtg_d = vec4f(0.);\n    rtg_k = vec4f(0.);\n";
    if pt_restir_di {
        s += "    rtg_di_active = true;\n";
    } else if sf.restir_di && clustered {
        // Forward-only and fallback draws share this module. Only fs_rtg
        // supplies the city receiver. Other receiver types specialize separately.
        s += "    sky_rdi_opaque = true;\n";
    }
    s += "}\n\nfn rtg_pack(color: vec4f) -> RtgOut {\n    var out: RtgOut;\n    out.color = color;\n";
    for (slot, _) in &layout {
        if *slot == GSlot::A && compact_ab {
            s += "    out.a = rc_encode_diffuse(rtg_a.rgb, look.key.w);\n";
            if sf.cache_precision {
                s += "    out.color = rc_preserve_residual(out.color, rtg_a.rgb, out.a, look.key.w);\n";
            }
        } else if *slot == GSlot::B && compact_ab {
            s += "    out.b = vec4<f32>(rtg_b.rgb * 3.0, rtg_b.a);\n";
        } else {
            s += &format!("    out.{0} = rtg_{0};\n", slot.name());
        }
    }
    s += "    return out;\n}\n";
    s += &format!("\n@fragment\nfn fs_rtg(in: {input}) -> RtgOut {{\n    rtg_init();\n    let shaded = {shade};\n    return rtg_pack(shaded);\n}}\n");
    s
}

/// Ensure a composed city shader carries the RT G-buffer hook and `fs_rtg` entry point
/// when `--radiance-cache` runs standalone (without `--rt-gi`, `--rt-reflect`, `--glass-rt`,
/// or `--rt-shadows`). No-op when `fs_rtg` is already present.
pub fn ensure_rt_gbuf_wgsl(src: String, gi: bool, refl: bool, shadows: bool) -> String {
    if src.contains("fn fs_rtg") {
        return src;
    }
    let hook_sel = crate::look::sf_select(&crate::thin_cloth::hook(crate::rooms_reflect_rooms::hook(HOOK).into_owned()));
    let hooked = if src.contains(HOOK_MARKER) {
        src.replace(HOOK_MARKER, &hook_sel)
    } else {
        src
    };
    let pt_restir_di = crate::look::shader_features().pt_restir_di;
    let extra = crate::look::sf_select(&use_wgsl_with_local(gi || pt_restir_di, refl || pt_restir_di, shadows, pt_restir_di));
    format!("{hooked}\n{extra}")
}

/// The composite's uniform (rt_composite.wgsl `RtCompositeView`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RtCompositeView {
    pub gi: [f32; 4],
    pub refl: [f32; 4],
    pub size: [f32; 4],
    pub misc: [f32; 4],
    /// (`--rt-shadows`) x 1 when active, y weight, z fade start (m), w fade end (m).
    pub shadow: [f32; 4],
    /// (`--rt-shadows`) x EO_RT_SHADOW_DEBUG (0 off, 1 vis_rt, 2 vis_csm, 3 diff, 4 blocker dist), yzw spare.
    pub shadow_dbg: [f32; 4],
    /// (`--underwater-gi-atten`) x sea_level_y (m), y active (1/0), z waterline blend half-width (m), w scatter gain.
    pub water_gi: [f32; 4],
    /// (`--restir-di`) x restir_on (0 off, 1 full gb_b, 2 compact 3x-packed gb_b), y weight, z (`--one-light-cache`) no
    /// read of the world probes, w a sum: 1 (`--rooms-reflect-rooms`), 2 (`--thin-edges-keep-light`).
    pub restir: [f32; 4],
    /// (`--interior-pbr`) the market's enclosure (rt_scene.rs `pack_interior_box`'s rows: xy origin,
    /// zw extent; the inverse basis; floor, ceiling, 1 when set), zero without it. Written only
    /// with its code compiled in (`RtComposite::view_len`): the uniform as before without it.
    pub int_origin_extent: [f32; 4],
    pub int_inv_basis: [f32; 4],
    pub int_y_active: [f32; 4],
}

/// A traced result the composite adds: its half-resolution view and view
/// depth, its weight, fade (m) and debug view; `keep` the diffuse light's
/// kept screen-space occlusion (unused by reflections and shadows).
pub struct RtResult<'a> {
    pub result: &'a wgpu::TextureView,
    pub z: &'a wgpu::TextureView,
    pub weight: f32,
    pub fade: (f32, f32),
    pub keep: f32,
    pub debug: u32,
}

type BgKey = (
    wgpu::Texture,
    Option<wgpu::Texture>,
    Option<wgpu::Texture>,
    Option<wgpu::Texture>,
    Option<wgpu::Texture>,
    Option<wgpu::Texture>,
    Option<wgpu::Texture>,
);

/// Half-resolution DDGI evaluation targets for standalone `--radiance-cache` (`!rt_gi`).
struct RcHalfState {
    size: (u32, u32),
    irr: wgpu::TextureView,
    z: wgpu::TextureView,
    /// Cached compute bind group keyed by depth texture (rebuilt on resize or depth swap).
    bg: Option<(wgpu::Texture, wgpu::BindGroup)>,
}

/// Other consumers of the same opaque lists. A compiled pipeline can
/// miss this view, so keep only the inputs actually sent to composite.
#[derive(Clone, Copy, Default)]
pub(crate) struct DirectRoutes {
    pub pt_direct: bool,
    pub props: bool,
    pub car_slots: u32,
    pub people: bool,
    pub reflection: Option<&'static str>,
}

struct State {
    direct_routes: DirectRoutes,
    gbuf: Option<((u32, u32), Vec<wgpu::TextureView>)>,
    /// The bind group and what it was made over (depth, GI or half-res DDGI, half-res reflection, full-res glass reflection, shadow).
    bg: Option<(BgKey, wgpu::BindGroup)>,
    rc_half: Option<RcHalfState>,
    /// Active DRS sub-rectangle inside `gbuf` (`None` when DRS is off).
    active_size: Option<(u32, u32)>,
    /// (`--drop-replaced-light`) this frame's composite says what it kept, and the target.
    kept_on: bool,
    /// the last composite replaced the colour with a debug view
    replacing: bool,
    kept: Option<((u32, u32), wgpu::TextureView)>,
    /// (`--room-contact-shade`) the last frame's factor for rooms, bound in `bg`.
    room_shade: Option<wgpu::TextureView>,
}

/// Half-resolution compute pre-pass for standalone `--radiance-cache` (`!rt_gi`): evaluates the
/// 3-cascade DDGI probe field once per 2x2 pixel block (4x fewer D2Array fetches than full-res),
/// then `rt_composite.wgsl` applies normal+depth joint-bilateral upsampling with full-res albedo/AO.
const RC_EVAL_HALF_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var rc_gb_n: texture_2d<f32>;
@group(0) @binding(2) var rc_depth: texture_depth_2d;
@group(0) @binding(3) var rc_half_irr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var rc_half_z: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var<uniform> rc_half_sz: vec4<u32>;

@compute @workgroup_size(8, 8)
fn rc_eval_half(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rc_half_sz.x || gid.y >= rc_half_sz.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let px = min(hp * 2, vec2<i32>(rc_half_sz.zw) - 1);
    let gn = textureLoad(rc_gb_n, px, 0);
    if (gn.a < 0.25) {
        textureStore(rc_half_irr, hp, vec4<f32>(0.0));
        textureStore(rc_half_z, hp, vec4<f32>(-1.0, 0.0, 0.0, 0.0));
        return;
    }
    let d = textureLoad(rc_depth, px, 0);
    if (d <= 0.0) {
        textureStore(rc_half_irr, hp, vec4<f32>(0.0));
        textureStore(rc_half_z, hp, vec4<f32>(-1.0, 0.0, 0.0, 0.0));
        return;
    }
    let dims = vec2<f32>(rc_half_sz.zw);
    let uv = (vec2<f32>(px) + 0.5) / dims;
    let w4 = look.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let rel = w4.xyz / w4.w;
    let vd = dot(rel, look.cam_fwd.xyz);
    if (vd <= 0.0 || vd >= 325.0) {
        textureStore(rc_half_irr, hp, vec4<f32>(0.0));
        textureStore(rc_half_z, hp, vec4<f32>(-1.0, 0.0, 0.0, 0.0));
        return;
    }
    let n = normalize(gn.xyz * 2.0 - 1.0);
    let v = normalize(-rel + vec3<f32>(1e-6, 0.0, 0.0));
    let ddgi = rc_sample_irradiance(rel + look.cam_pos.xyz, n, v);
    textureStore(rc_half_irr, hp, ddgi);
    textureStore(rc_half_z, hp, vec4<f32>(vd, 0.0, 0.0, 0.0));
}
"#;

/// Full WGSL source for the half-resolution standalone DDGI evaluation compute pass.
pub fn rc_eval_half_shader_source() -> String {
    format!("{}\n{}\n{}", crate::look::look_common_source(), crate::radiance_cache::sample_wgsl_at(1), RC_EVAL_HALF_WGSL)
}

/// The G-buffer and the composite (made with an option on a device with ray queries).
pub struct RtComposite {
    pub gi: bool,
    pub refl: bool,
    pub shadows: bool,
    pub pt_restir_di: bool,
    pub interior_pbr_rows: bool,
    pub radiance_cache: bool,
    pub restir_di: bool,
    /// True when standalone `--radiance-cache` or `--restir-di` runs the half-res DDGI pre-eval / compact G-buffer path.
    pub rc_compact: bool,
    /// True when `GSlot::A` (`Rgb10a2Unorm`) + `GSlot::B` (`Rgba8Unorm`) use compact 4 B/px encoding.
    pub compact_ab: bool,
    shade_fix: bool,
    layout: Vec<(GSlot, wgpu::TextureFormat)>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    look_buf: wgpu::Buffer,
    view_buf: wgpu::Buffer,
    /// (`--interior-volumes`) multi-volume interior buffer bound at `@group(0) @binding(16)` when active.
    interior_volumes_buf: Option<wgpu::Buffer>,
    /// Empty placeholder bind group for groups 1 & 2 when `--radiance-cache` binds `@group(3)`.
    empty_bg: Option<wgpu::BindGroup>,
    /// Half-resolution DDGI evaluation pipeline + layout + size uniform (standalone `--radiance-cache` without `--rt-gi`).
    rc_eval_pipe: Option<wgpu::ComputePipeline>,
    rc_eval_bgl: Option<wgpu::BindGroupLayout>,
    rc_eval_sz_buf: Option<wgpu::Buffer>,
    /// The bytes of `RtCompositeView` written: all with the market's interior code compiled in,
    /// else all but its enclosure rows (the write as before).
    view_len: usize,
    bgl: wgpu::BindGroupLayout,
    add: wgpu::RenderPipeline,
    replace: wgpu::RenderPipeline,
    /// (`--drop-replaced-light`) `add` and `replace` with the `kept` target beside the colour.
    kept: Option<[wgpu::RenderPipeline; 2]>,
    /// (`--room-contact-shade`) its binding is made.
    room_shade: bool,
    /// 1 x 1 stand-ins for what an option does not make (rgba16float, r32float).
    stand_in: (wgpu::TextureView, wgpu::TextureView),
    state: std::sync::Mutex<State>,
    pub(crate) receiver_counts: Option<receiver_counts::Counts>,
}

/// The composite's shader source.
pub fn shader_source() -> String {
    // (`--interior-pbr`, `--interior-volumes`, `--rt-refine`, `--radiance-cache`) their blocks (`// sf:`) with their code compiled in.
    let sf = crate::look::shader_features();
    let rc_src = if sf.radiance_cache {
        format!("{}\n", crate::radiance_cache::sample_wgsl_at(3))
    } else {
        String::new()
    };
    let mut s = format!("{}\n{}{}", crate::look::look_common_source(), rc_src, crate::look::sf_select(crate::wgsl!("rt_composite.wgsl")));
    if sf.rt_gi && !sf.path_trace && crate::rt_gi::lumen_screen_probes_enabled()
        && crate::rt_gi::lumen_probe_visibility_enabled() {
        crate::rt_gi::lumen::guarded_composite(&mut s);
    }
    crate::room_edge_light::composite(&mut s);
    if crate::rt_reflect::lumen_opaque_enabled() {
        s = s.replace("// lr:weight ", "");
        s.push_str(crate::wgsl!("lumen/reflection_weight.wgsl"));
    }
    if sf.radiance_cache || sf.path_trace {
        s.push('\n');
        s.push_str(&crate::look::sf_select(crate::wgsl!("cache_precision.wgsl")));
        if sf.radiance_cache && sf.cache_visibility {
            s.push('\n');
            s.push_str(crate::wgsl!("cache_visibility.wgsl"));
        }
    }
    if sf.interior_volumes_active() {
        s.push_str("\n@group(0) @binding(16) var<storage, read> lx_interiors: array<InteriorVolume>;\n");
        s.push_str(&crate::look::sf_select(&crate::interior_volumes::wgsl_all()));
    }
    // (`--one-light-cache`) the probes' read behind a bit, where no traced scene filled their
    // visibility test, so what it reads is zero
    if crate::one_light_cache::launched() && s.contains("/* lrc:visibility */ return false;") {
        crate::rt_waves::swap(&mut s, "((!rt_gi_applied && rc_view.misc.x <= 1.5", "((rc_view.restir.z < 0.5 && !rt_gi_applied && rc_view.misc.x <= 1.5");
    }
    crate::thin_edges::mend(&mut s);
    crate::room_contact_shade::composite(crate::rooms_reflect_rooms::composite(crate::rt_reflect::mirror::composite(s)))
}

impl RtComposite {
    pub(crate) fn record_direct_routes(
        &self,
        props: bool,
        car_slots: u32,
        people: bool,
        di: bool,
        reflected: bool,
        pt_specular: bool,
    ) {
        self.state.lock().unwrap().direct_routes = DirectRoutes {
            pt_direct: self.pt_restir_di && di,
            props,
            car_slots,
            people,
            reflection: if pt_specular { Some("path_trace") } else { reflected.then_some("rt_reflect") },
        };
    }

    pub(crate) fn clear_direct_routes(&self) {
        self.state.lock().unwrap().direct_routes = DirectRoutes::default();
    }

    pub(crate) fn direct_routes(&self) -> DirectRoutes {
        self.state.lock().unwrap().direct_routes
    }

    /// (`--room-contact-shade`) What the next `encode_all_full` reads; none: the light as it is.
    pub(crate) fn set_room_shade(&self, view: Option<wgpu::TextureView>) {
        if !self.room_shade {
            return;
        }
        let mut st = self.state.lock().unwrap();
        if st.room_shade != view {
            st.room_shade = view;
            st.bg = None;
        }
    }

    pub(crate) fn sample_sun(&self, enc: &mut wgpu::CommandEncoder, samples: &crate::light_samples::Samples, regional: bool) {
        if self.shadows && samples.moving_gold_diagnostics() {
            samples.composite(enc, &self.look_buf, &self.view_buf, self.shade_fix, regional);
        }
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, look_buf: &wgpu::Buffer, gi: bool, refl: bool, shadows: bool) -> Self {
        Self::new_with_interiors_and_rc(device, queue, look_buf, None, None, gi, refl, shadows)
    }

    pub fn new_with_interiors(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        look_buf: &wgpu::Buffer,
        interior_volumes_buf: Option<&wgpu::Buffer>,
        gi: bool,
        refl: bool,
        shadows: bool,
    ) -> Self {
        Self::new_with_interiors_and_rc(device, queue, look_buf, interior_volumes_buf, None, gi, refl, shadows)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_interiors_and_rc(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        look_buf: &wgpu::Buffer,
        interior_volumes_buf: Option<&wgpu::Buffer>,
        rc_bgl: Option<&wgpu::BindGroupLayout>,
        gi: bool,
        refl: bool,
        shadows: bool,
    ) -> Self {
        // (`--interior-pbr`) the enclosure's rows only with its code compiled in: the uniform as before without it.
        let sf = crate::look::shader_features();
        let pt_restir_di = sf.pt_restir_di;
        let restir_di = sf.restir_di;
        let interior_pbr_rows = sf.interior_pbr && sf.supermarket;
        let radiance_cache = sf.radiance_cache && rc_bgl.is_some();
        let rc_compact = (radiance_cache || restir_di) && !gi && !pt_restir_di;
        let compact_ab = compact_diffuse_gbuf(gi, refl || pt_restir_di, sf);
        let base_len = std::mem::offset_of!(RtCompositeView, int_origin_extent);
        let view_len = base_len + if interior_pbr_rows { 48 } else { 0 } + if pt_restir_di { 16 } else { 0 };
        let view_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rt-composite-view"), size: view_len as u64, usage: crate::light_samples::sample_usage(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST), mapped_at_creation: false });
        let f = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let mut bgl_entries = vec![
            f(0, ubuf),
            f(1, ubuf),
            f(2, tex),
            f(3, tex),
            f(4, tex),
            f(5, depth_tex),
            f(6, tex),
            f(7, tex),
            f(8, tex),
            f(9, tex),
            f(10, tex),
            f(11, tex),
            f(12, tex),
            f(13, tex),
            f(14, tex),
            f(15, tex),
        ];
        let iv_buf = sf.interior_volumes_active().then(|| {
            bgl_entries.push(f(16, sbuf));
            interior_volumes_buf.cloned().unwrap_or_else(|| crate::interior_volumes::create_buffer(device))
        });
        if restir_di {
            bgl_entries.push(f(17, tex));
        }
        let reference = !restir_di && !pt_restir_di && gi && !compact_ab
            && crate::light_samples::clustered::supported_view();
        let contact_taps = gi && !sf.path_trace && !pt_restir_di && receiver_counts::contact::requested();
        let receiver_counts = if contact_taps || reference || (restir_di && !pt_restir_di && crate::restir_di::evidence::enabled()) {
            receiver_counts::Counts::new(device)
        } else { None };
        if receiver_counts.is_some() {
            bgl_entries.push(f(receiver_counts::BINDING, wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false, min_binding_size: None,
            }));
        }
        if pt_restir_di {
            bgl_entries.push(f(18, tex));
            bgl_entries.push(f(19, tex));
        }
        let room_shade = crate::room_contact_shade::built();
        if room_shade {
            bgl_entries.push(f(crate::room_contact_shade::BINDING, tex));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-composite-bgl"),
            entries: &bgl_entries,
        });
        let (empty_bgl, empty_bg) = if radiance_cache {
            let ebgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rt-composite-bgl-empty"),
                entries: &[],
            });
            let ebg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-composite-bg-empty"),
                layout: &ebgl,
                entries: &[],
            });
            (Some(ebgl), Some(ebg))
        } else {
            (None, None)
        };
        let shade_fix = crate::shade_fix::enabled();
        let mut source = crate::shade_fix::with_enabled(shade_fix, shader_source);
        if receiver_counts.is_some() && contact_taps {
            source = receiver_counts::contact::instrument(source);
        } else if receiver_counts.is_some() {
            source = receiver_counts::instrument(source);
            if reference {
                source = crate::light_samples::clustered::composite(source);
            }
        }
        // (`--drop-replaced-light`) not where A is compact: it has no sign
        let kept_source = (crate::city_bins::old_light::requested() && !sf.path_trace && !compact_ab && !rc_compact)
            .then(|| crate::city_bins::old_light::composite_source(&source))
            .flatten();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rt_composite.wgsl"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let layouts: Vec<Option<&wgpu::BindGroupLayout>> = if radiance_cache {
            vec![Some(&bgl), empty_bgl.as_ref(), empty_bgl.as_ref(), rc_bgl]
        } else {
            vec![Some(&bgl)]
        };
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rt-composite"), bind_group_layouts: &layouts, immediate_size: 0 });
        let build = |label: &str, blend: Option<wgpu::BlendState>, module: &wgpu::ShaderModule, kept: bool| {
            let colour = Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL });
            let kept_target = Some(wgpu::ColorTargetState { format: crate::city_bins::old_light::KEPT, blend: None, write_mask: wgpu::ColorWrites::ALL });
            let targets = [colour, kept_target];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module, entry_point: Some("rc_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState { module, entry_point: Some("rc_fs"), compilation_options: Default::default(), targets: &targets[..1 + usize::from(kept)] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let added = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let add = build("rt-composite-add", Some(added), &module, false);
        let replace = build("rt-composite-debug", None, &module, false);
        let kept = kept_source.map(|source| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rt_composite.wgsl kept"), source: wgpu::ShaderSource::Wgsl(source.into()) });
            [build("rt-composite-add-kept", Some(added), &module, true), build("rt-composite-debug-kept", None, &module, true)]
        });
        let one = |label: &str, format| {
            device
                .create_texture(&wgpu::TextureDescriptor { label: Some(label), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] })
                .create_view(&Default::default())
        };
        let (rc_eval_pipe, rc_eval_bgl, rc_eval_sz_buf) = if rc_compact && radiance_cache {
            let cs = wgpu::ShaderStages::COMPUTE;
            let ce = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
            let ebgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rc-eval-half-bgl"),
                entries: &[
                    ce(0, ubuf),
                    ce(1, tex),
                    ce(2, depth_tex),
                    ce(3, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }),
                    ce(4, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::R32Float, view_dimension: wgpu::TextureViewDimension::D2 }),
                    ce(5, ubuf),
                ],
            });
            let emod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rc-eval-half.wgsl"),
                source: wgpu::ShaderSource::Wgsl(rc_eval_half_shader_source().into()),
            });
            let elayout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rc-eval-half-pl"),
                bind_group_layouts: &[Some(&ebgl), rc_bgl],
                immediate_size: 0,
            });
            let epipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rc-eval-half"),
                layout: Some(&elayout),
                module: &emod,
                entry_point: Some("rc_eval_half"),
                compilation_options: Default::default(),
                cache: None,
            });
            let esz = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rc-eval-half-size"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(epipe), Some(ebgl), Some(esz))
        } else {
            (None, None, None)
        };
        let stand_in = (one("rt-stand-in", wgpu::TextureFormat::Rgba16Float), one("rt-stand-in-z", wgpu::TextureFormat::R32Float));
        Self {
            gi,
            refl,
            shadows,
            pt_restir_di,
            interior_pbr_rows,
            radiance_cache,
            restir_di,
            rc_compact,
            compact_ab,
            shade_fix,
            layout: gbuffer_layout_full(gi || radiance_cache || restir_di, refl, shadows, compact_ab, pt_restir_di),
            device: device.clone(),
            queue: queue.clone(),
            look_buf: look_buf.clone(),
            view_buf,
            interior_volumes_buf: iv_buf,
            empty_bg,
            rc_eval_pipe,
            rc_eval_bgl,
            rc_eval_sz_buf,
            view_len,
            bgl,
            add,
            replace,
            kept,
            room_shade,
            receiver_counts,
            stand_in,
            state: std::sync::Mutex::new(State { direct_routes: DirectRoutes::default(), gbuf: None, bg: None, rc_half: None, active_size: None, kept_on: false, replacing: false, kept: None, room_shade: None }),
        }
    }

    /// Set the active DRS render sub-rectangle (`None` when DRS is off or at full scale).
    /// G-buffer and half-res DDGI targets remain allocated at full output size (zero reallocation).
    pub fn set_active_size(&self, active: Option<(u32, u32)>) {
        self.state.lock().unwrap().active_size = active;
    }

    /// (`--drop-replaced-light`) whether this composite can say what it kept.
    pub(crate) fn says_kept(&self) -> bool {
        self.kept.is_some()
    }

    /// (`--drop-replaced-light`) whether the last composite drew a debug view.
    pub(crate) fn replacing(&self) -> bool {
        self.state.lock().unwrap().replacing
    }

    /// (`--drop-replaced-light`) this frame's composite writes `kept`, a target of `size`.
    pub(crate) fn set_kept(&self, size: Option<(u32, u32)>) {
        let mut st = self.state.lock().unwrap();
        let size = size.filter(|_| self.kept.is_some());
        st.kept_on = size.is_some();
        let Some(size) = size else { return };
        if st.kept.as_ref().map(|k| k.0) != Some(size) {
            let view = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rt-composite-kept"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::city_bins::old_light::KEPT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }).create_view(&Default::default());
            st.kept = Some((size, view));
        }
    }

    /// (`--drop-replaced-light`) the target, in a frame that writes it.
    pub(crate) fn kept_view(&self) -> Option<wgpu::TextureView> {
        let st = self.state.lock().unwrap();
        st.kept.as_ref().filter(|_| st.kept_on).map(|k| k.1.clone())
    }

    /// Nothing was composited: all of the old light is kept.
    fn keep_all(&self, enc: &mut wgpu::CommandEncoder) {
        let Some(view) = self.kept_view() else { return };
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rt-composite-kept"),
            color_attachments: &[Some(kept_attachment(&view))],
            depth_stencil_attachment: None,
            timestamp_writes: crate::pass_stamps::stamp("rt-composite-kept").render(),
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    /// The G-buffer's formats in attachment order (the city's `opaque_rt_pipeline`).
    pub fn formats(&self) -> Vec<wgpu::TextureFormat> {
        self.layout.iter().map(|(_, f)| *f).collect()
    }

    /// The G-buffer's views for an output of `size` (made or remade here), in
    /// attachment order.
    pub fn gbuffer_views(&self, size: (u32, u32)) -> Vec<wgpu::TextureView> {
        let mut st = self.state.lock().unwrap();
        if st.gbuf.as_ref().map(|g| g.0) != Some(size) {
            let views = self
                .layout
                .iter()
                .map(|(slot, format)| {
                    self.device
                        .create_texture(&wgpu::TextureDescriptor {
                            label: Some(&format!("rt-gbuffer-{}", slot.name())),
                            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: *format,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                            view_formats: &[],
                        })
                        .create_view(&Default::default())
                })
                .collect();
            st.gbuf = Some((size, views));
            st.bg = None;
            st.rc_half = None;
        }
        st.gbuf.as_ref().unwrap().1.clone()
    }

    /// A G-buffer value's view (once made).
    pub fn view(&self, slot: GSlot) -> Option<wgpu::TextureView> {
        let st = self.state.lock().unwrap();
        let k = self.layout.iter().position(|(s, _)| *s == slot)?;
        st.gbuf.as_ref().map(|g| g.1[k].clone())
    }

    /// Bytes of the G-buffer (once made).
    pub fn bytes(&self) -> u64 {
        let st = self.state.lock().unwrap();
        let per: u64 = self.layout.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum();
        st.gbuf.as_ref().map(|g| g.0 .0 as u64 * g.0 .1 as u64 * per).unwrap_or(0)
    }

    /// The composite into `hdr` of what was traced this frame (nothing when
    /// neither result is given). Its timestamps are `lighting::Q_RT_COMPOSITE`.
    /// `interior`: (`--interior-pbr`) the market's enclosure rows (rt_scene.rs `RtScene::interior_box_gpu`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, hdr: &wgpu::TextureView, gi: Option<RtResult>, refl: Option<RtResult>, interior: Option<[[f32; 4]; 3]>, ts: lighting::Ts<'_>) {
        self.encode_all(enc, depth, hdr, gi, refl, None, None, interior, ts);
    }

    /// The composite into `hdr`, with an optional full-resolution architectural
    /// glass reflection target (`glass_refl`, `--glass-rt`) read 1:1 on glass
    /// pixels (`GSlot::N.a >= 0.85`) instead of the half-resolution upsample.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_glass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, gi, refl, glass_refl, None, None, false, None, 0, None, interior, ts);
    }

    /// The composite into `hdr` of all active traced passes: diffuse GI (`--rt-gi`),
    /// reflections (`--rt-reflect`), full-resolution glass (`--glass-rt`), and
    /// primary sun shadows (`--rt-shadows`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_all(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, gi, refl, glass_refl, shadow, None, false, None, 0, None, interior, ts);
    }

    /// The composite into `hdr` with `--path-trace` (optionally alongside `--rt-reflect`,
    /// `--glass-rt`, and `--rt-shadows`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_path_trace(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        pt: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, pt, refl, glass_refl, shadow, None, true, None, 0, None, interior, ts);
    }

    /// Same as [`Self::encode_path_trace`], additionally binding the 3-cascade DDGI radiance
    /// cache sample bind group at `@group(3)` when `--radiance-cache` is active.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_path_trace_with_rc(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        pt: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, pt, refl, glass_refl, shadow, None, true, rc_bg, rc_debug, None, interior, ts);
    }

    /// Composite path-traced diffuse GI, specular reflections, PT ReSTIR DI direct local
    /// lights, hardware RT sun shadows, optional standalone ReSTIR DI, and optional DDGI radiance cache into `hdr`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_path_trace_full(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        pt: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        di: Option<RtResult>,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        restir_di: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, pt, refl, glass_refl, shadow, di, true, rc_bg, rc_debug, restir_di, interior, ts);
    }

    /// Same as [`Self::encode_path_trace_with_rc`], additionally compositing half-resolution
    /// ReSTIR DI shadowed local-light irradiance (`--restir-di`) when active.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_path_trace_with_rc_and_restir(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        pt: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        restir_di: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, pt, refl, glass_refl, shadow, None, true, rc_bg, rc_debug, restir_di, interior, ts);
    }

    // Call only after this frame's half-resolution evaluation. These
    // are the raw inputs to reconstruction, not the final receiver value.
    pub(crate) fn capture_cache_half(&self, enc: &mut wgpu::CommandEncoder, samples: &crate::light_samples::Samples) {
        let st = self.state.lock().unwrap();
        if let Some(half) = &st.rc_half {
            samples.capture(enc, "cache_irradiance", &half.irr);
            samples.capture(enc, "cache_depth", &half.z);
        }
    }

    /// Same as [`Self::encode_all`], additionally binding the 3-cascade DDGI radiance cache
    /// sample bind group at `@group(3)` when `--radiance-cache` is active.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_all_with_rc(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, gi, refl, glass_refl, shadow, None, false, rc_bg, rc_debug, None, interior, ts);
    }

    /// Composite all active passes plus optional PT ReSTIR DI and standalone ReSTIR DI direct local lighting.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_all_full(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        di: Option<RtResult>,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        restir_di: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, gi, refl, glass_refl, shadow, di, false, rc_bg, rc_debug, restir_di, interior, ts);
    }

    /// Same as [`Self::encode_all_with_rc`], additionally compositing half-resolution ReSTIR DI
    /// shadowed local-light irradiance (`--restir-di`) when active.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_all_with_rc_and_restir(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        restir_di: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all_inner(enc, depth, hdr, gi, refl, glass_refl, shadow, None, false, rc_bg, rc_debug, restir_di, interior, ts);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_all_inner(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        di: Option<RtResult>,
        path_trace: bool,
        rc_bg: Option<&wgpu::BindGroup>,
        rc_debug: u32,
        restir_di: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        let rc_active = self.radiance_cache && rc_bg.is_some();
        let di_bound = di.filter(|_| self.pt_restir_di);
        let restir_bound = restir_di.filter(|_| self.restir_di);
        let restir_active = restir_bound.is_some();
        if gi.is_none() && refl.is_none() && shadow.is_none() && di_bound.is_none() && !rc_active && !restir_active {
            self.keep_all(enc);
            lighting::empty_span(enc, ts, lighting::Q_RT_COMPOSITE, "rt-composite (idle)");
            return;
        }
        let dt = depth.texture();
        let mut st = self.state.lock().unwrap();
        let Some((alloc_size, gb)) = st.gbuf.clone() else {
            lighting::empty_span(enc, ts, lighting::Q_RT_COMPOSITE, "rt-composite (no G-buffer)");
            return;
        };
        let active_size = st.active_size.map_or(alloc_size, |(w, h)| (w.clamp(1, alloc_size.0.max(1)), h.clamp(1, alloc_size.1.max(1))));
        let size = active_size;
        let glass_bound = glass_refl.filter(|_| refl.is_some());
        let shadow_bound = shadow.filter(|_| self.shadows);
        let rc_dbg_active = if rc_active { rc_debug } else { 0 };
        let use_rc_half = rc_active && gi.is_none() && rc_dbg_active == 0 && self.rc_eval_pipe.is_some();
        let alloc_half = ((alloc_size.0 / 2).max(1), (alloc_size.1 / 2).max(1));
        let half_u = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        if use_rc_half {
            let need_alloc = st.rc_half.as_ref().is_none_or(|h| h.size != alloc_half);
            if need_alloc {
                let make_half = |label: &str, format| {
                    self.device
                        .create_texture(&wgpu::TextureDescriptor {
                            label: Some(label),
                            size: wgpu::Extent3d { width: alloc_half.0, height: alloc_half.1, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                            view_formats: &[],
                        })
                        .create_view(&Default::default())
                };
                st.rc_half = Some(RcHalfState {
                    size: alloc_half,
                    irr: make_half("rc-half-irr", wgpu::TextureFormat::Rgba16Float),
                    z: make_half("rc-half-z", wgpu::TextureFormat::R32Float),
                    bg: None,
                });
                st.bg = None;
            }
            let n_view = self.layout.iter().position(|(s, _)| *s == GSlot::N).map(|k| &gb[k]).unwrap_or(&self.stand_in.0);
            let hstate = st.rc_half.as_mut().unwrap();
            if hstate.bg.as_ref().is_none_or(|(t, _)| t != dt) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rc-eval-half-bg"),
                    layout: self.rc_eval_bgl.as_ref().unwrap(),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(n_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hstate.irr) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&hstate.z) },
                        wgpu::BindGroupEntry { binding: 5, resource: self.rc_eval_sz_buf.as_ref().unwrap().as_entire_binding() },
                    ],
                });
                hstate.bg = Some((dt.clone(), bg));
            }
            let sz_words: [u32; 4] = [half_u.0, half_u.1, size.0, size.1];
            self.queue.write_buffer(self.rc_eval_sz_buf.as_ref().unwrap(), 0, bytemuck::cast_slice(&sz_words));
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rc-eval-half"),
                timestamp_writes: ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(b + lighting::Q_RT_COMPOSITE),
                    end_of_pass_write_index: None,
                }),
            });
            cpass.set_pipeline(self.rc_eval_pipe.as_ref().unwrap());
            cpass.set_bind_group(0, &hstate.bg.as_ref().unwrap().1, &[]);
            cpass.set_bind_group(1, rc_bg.unwrap(), &[]);
            cpass.dispatch_workgroups(half_u.0.div_ceil(8), half_u.1.div_ceil(8), 1);
        }
        let gi_tex_key = gi
            .as_ref()
            .map(|r| r.result.texture().clone())
            .or_else(|| use_rc_half.then(|| st.rc_half.as_ref().unwrap().irr.texture().clone()));
        let key: BgKey = (
            dt.clone(),
            gi_tex_key,
            refl.as_ref().map(|r| r.result.texture().clone()),
            glass_bound.map(|v| v.texture().clone()),
            shadow_bound.as_ref().map(|r| r.result.texture().clone()),
            di_bound.as_ref().map(|r| r.result.texture().clone()),
            restir_bound.map(|v| v.texture().clone()),
        );
        if st.bg.as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let at = |slot: GSlot| self.layout.iter().position(|(s, _)| *s == slot).map(|k| &gb[k]).unwrap_or(&self.stand_in.0);
            let tv = |v| wgpu::BindingResource::TextureView(v);
            let (gi_r, gi_z) = if let Some(r) = gi.as_ref() {
                (r.result, r.z)
            } else if use_rc_half {
                let hs = st.rc_half.as_ref().unwrap();
                (&hs.irr, &hs.z)
            } else {
                (&self.stand_in.0, &self.stand_in.1)
            };
            let (rf_r, rf_z) = refl.as_ref().map(|r| (r.result, r.z)).unwrap_or((&self.stand_in.0, &self.stand_in.1));
            let gl_r = glass_bound.unwrap_or(&self.stand_in.0);
            let (sh_r, sh_z) = shadow_bound.as_ref().map(|r| (r.result, r.z)).unwrap_or((&self.stand_in.0, &self.stand_in.1));
            let mut bg_entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.view_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tv(at(GSlot::A)) },
                wgpu::BindGroupEntry { binding: 3, resource: tv(at(GSlot::B)) },
                wgpu::BindGroupEntry { binding: 4, resource: tv(at(GSlot::N)) },
                wgpu::BindGroupEntry { binding: 5, resource: tv(depth) },
                wgpu::BindGroupEntry { binding: 6, resource: tv(gi_r) },
                wgpu::BindGroupEntry { binding: 7, resource: tv(gi_z) },
                wgpu::BindGroupEntry { binding: 8, resource: tv(at(GSlot::C)) },
                wgpu::BindGroupEntry { binding: 9, resource: tv(at(GSlot::D)) },
                wgpu::BindGroupEntry { binding: 10, resource: tv(rf_r) },
                wgpu::BindGroupEntry { binding: 11, resource: tv(rf_z) },
                wgpu::BindGroupEntry { binding: 12, resource: tv(gl_r) },
                wgpu::BindGroupEntry { binding: 13, resource: tv(at(GSlot::K)) },
                wgpu::BindGroupEntry { binding: 14, resource: tv(sh_r) },
                wgpu::BindGroupEntry { binding: 15, resource: tv(sh_z) },
            ];
            if let Some(iv_buf) = self.interior_volumes_buf.as_ref() {
                bg_entries.push(wgpu::BindGroupEntry { binding: 16, resource: iv_buf.as_entire_binding() });
            }
            if self.restir_di {
                let rdi_v = restir_bound.unwrap_or(&self.stand_in.0);
                bg_entries.push(wgpu::BindGroupEntry { binding: 17, resource: tv(rdi_v) });
            }
            if self.pt_restir_di {
                let (di_r, di_z) = di_bound.as_ref().map(|r| (r.result, r.z)).unwrap_or((&self.stand_in.0, &self.stand_in.1));
                bg_entries.push(wgpu::BindGroupEntry { binding: 18, resource: tv(di_r) });
                bg_entries.push(wgpu::BindGroupEntry { binding: 19, resource: tv(di_z) });
            }
            if let Some(counts) = &self.receiver_counts {
                bg_entries.push(wgpu::BindGroupEntry {
                    binding: receiver_counts::BINDING, resource: counts.buffer.as_entire_binding(),
                });
            }
            if self.room_shade {
                bg_entries.push(wgpu::BindGroupEntry { binding: crate::room_contact_shade::BINDING, resource: tv(st.room_shade.as_ref().unwrap_or(&self.stand_in.0)) });
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-composite-bg"),
                layout: &self.bgl,
                entries: &bg_entries,
            });
            st.bg = Some((key, bg));
        }
        let half = ((size.0 / 2).max(1) as f32, (size.1 / 2).max(1) as f32);
        let debug = (
            gi.as_ref().map(|r| r.debug).unwrap_or(0),
            refl.as_ref().map(|r| r.debug).unwrap_or(0),
            shadow_bound.as_ref().map(|r| r.debug).unwrap_or(0),
        );
        let glass_on = if glass_bound.is_some() { 1.0 + crate::rt_reflect::mirror::composite_flag() } else { 0.0 };
        let gi_mode = if gi.is_some() {
            if path_trace {
                if self.compact_ab { 3.0 } else { 2.0 }
            } else {
                1.0
            }
        } else {
            0.0
        };
        let uw_gi_atten = crate::look::shader_features().underwater_gi_atten;
        let sea_level_y = eo_data::SEA_LEVEL_Y as f32 + eo_water::tide::offset_m() as f32;
        let v = RtCompositeView {
            gi: gi.as_ref().map(|r| [r.keep, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]),
            refl: refl.as_ref().map(|r| [glass_on, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]),
            size: [half.0, half.1, size.0 as f32, size.1 as f32],
            misc: [gi_mode, refl.as_ref().map_or(0.0, |r| 1.0 + r.keep), debug.0 as f32, debug.1 as f32],
            shadow: shadow_bound.as_ref().map(|r| [1.0, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]),
            shadow_dbg: [
                debug.2 as f32,
                shadow_bound.as_ref().map(|r| if r.keep > 0.0 { r.keep } else { 380.0 }).unwrap_or(380.0),
                if rc_active { if self.compact_ab { 2.0 } else { 1.0 } } else { 0.0 },
                if rc_dbg_active > 0 { rc_dbg_active as f32 } else if use_rc_half { -1.0 } else { 0.0 },
            ],
            water_gi: [sea_level_y, if uw_gi_atten { 1.0 } else { 0.0 }, 0.25, 0.45],
            restir: [
                if restir_active { if self.compact_ab { 2.0 } else { 1.0 } } else { 0.0 },
                1.0,
                // (`--one-light-cache` bit 1) no read of the world probes
                if crate::one_light_cache::bits() & crate::one_light_cache::COMPOSITE != 0 { 1.0 } else { 0.0 },
                // a sum: 1 (`--rooms-reflect-rooms`), 2 (`--thin-edges-keep-light`)
                f32::from(u8::from(crate::rooms_reflect_rooms::active()) + 2 * u8::from(crate::thin_edges::active())),
            ],
            int_origin_extent: interior.map_or([0.0; 4], |b| b[0]),
            int_inv_basis: interior.map_or([0.0; 4], |b| b[1]),
            int_y_active: interior.map_or([0.0; 4], |b| b[2]),
        };
        let di_row: [f32; 4] = di_bound.as_ref().map(|r| [1.0, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]);
        let mut packed = [0u8; std::mem::size_of::<RtCompositeView>() + 16];
        let base_len = std::mem::offset_of!(RtCompositeView, int_origin_extent);
        let raw = bytemuck::bytes_of(&v);
        packed[..base_len].copy_from_slice(&raw[..base_len]);
        let mut off = base_len;
        if self.interior_pbr_rows {
            packed[off..off + 48].copy_from_slice(&raw[base_len..base_len + 48]);
            off += 48;
        }
        if self.pt_restir_di {
            packed[off..off + 16].copy_from_slice(bytemuck::bytes_of(&di_row));
            off += 16;
        }
        debug_assert_eq!(off, self.view_len);
        self.queue.write_buffer(&self.view_buf, 0, &packed[..self.view_len]);
        let tw = ts.map(|(q, b)| wgpu::RenderPassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: if use_rc_half { None } else { Some(b + lighting::Q_RT_COMPOSITE) },
            end_of_pass_write_index: Some(b + lighting::Q_RT_COMPOSITE + 1),
        });
        st.replacing = debug.0 > 0 || debug.1 > 0 || debug.2 > 0 || rc_dbg_active > 0;
        let observation = self.receiver_counts.as_ref().filter(|_| !st.replacing
            && (restir_active || !self.restir_di || receiver_counts::contact::requested()))
            .and_then(|c| c.begin(&self.queue, self.shadows).map(|dst| (c, dst)));
        let kept_view = st.kept.as_ref().filter(|_| st.kept_on).map(|k| &k.1);
        let kept = self.kept.as_ref().zip(kept_view);
        let attachments = [
            Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } }),
            kept.map(|(_, view)| kept_attachment(view)),
        ];
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rt-composite"),
            color_attachments: &attachments[..1 + usize::from(kept.is_some())],
            depth_stencil_attachment: None,
            timestamp_writes: tw,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if active_size != alloc_size {
            pass.set_viewport(0.0, 0.0, active_size.0 as f32, active_size.1 as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, active_size.0, active_size.1);
        }
        let replacing = debug.0 > 0 || debug.1 > 0 || debug.2 > 0 || rc_dbg_active > 0;
        let [add, replace] = kept.map_or([&self.add, &self.replace], |(p, _)| [&p[0], &p[1]]);
        pass.set_pipeline(if replacing { replace } else { add });
        pass.set_bind_group(0, &st.bg.as_ref().unwrap().1, &[]);
        if let (Some(ebg), Some(rbg)) = (self.empty_bg.as_ref(), rc_bg.filter(|_| self.radiance_cache)) {
            pass.set_bind_group(1, ebg, &[]);
            pass.set_bind_group(2, ebg, &[]);
            pass.set_bind_group(3, rbg, &[]);
        }
        pass.draw(0..3, 0..1);
        drop(pass);
        if let Some((counts, dst)) = observation {
            counts.finish(enc, &dst);
        }
    }
}

/// (`--drop-replaced-light`) cleared to 1, all kept: what the composite discards it keeps.
fn kept_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 1.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustered_vehicle_probe_covers_the_wear_mask_entry() {
        use crate::{agents, car_wear, look};
        use wgpu::naga::{self, Statement};
        for restir_di in [false, true] {
            let features = look::ShaderFeatures {
                rt_gi: true, rt_reflect: true, rt_shadows: true, restir_di,
                car_materials: true, physical_materials: true,
                ..look::ShaderFeatures::NONE
            };
            for wear in [false, true] {
                let previous = car_wear::SCOPED_ON.replace(Some(wear));
                let src = look::with_shader_features(features, || {
                    let raw = agents::physical_materials_test_source()
                        .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
                    let cars = car_wear::module(raw);
                    let (input, shade) = car_wear::receiver_entry();
                    let receiver = agents::opaque_receiver_source(&cars, input, shade);
                    clustered_receiver_source(receiver, input, false)
                });
                car_wear::SCOPED_ON.set(previous);
                let module = naga::front::wgsl::parse_str(&src).unwrap();
                let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap();
                let (index, entry) = module.entry_points.iter().enumerate().find(|(_, e)| e.name == "fs_rtg").unwrap();
                let calls: Vec<_> = entry.function.body.iter().filter_map(|s| match s {
                    Statement::Call { function, .. } => module.functions[*function].name.as_deref(),
                    _ => None,
                }).collect();
                let at = |name: &str| calls.iter().position(|&f| f == name).unwrap();
                assert!(at("cl_start") < at(if wear { "ag_wear_shade" } else { "ag_shade" }));
                let (probe, _) = module.global_variables.iter().find(|(_, g)| g.binding.is_some_and(|b|
                    b.group == 1 && b.binding == crate::light_samples::lamp_receivers::DRAW_BINDING
                )).unwrap();
                assert!(info.get_entry_point(index)[probe].intersects(naga::valid::GlobalUse::WRITE | naga::valid::GlobalUse::ATOMIC));
            }
        }
    }

    #[test]
    fn the_hook_is_spliced_only_with_an_option() {
        let src = crate::wgsl!("look_light.wgsl");
        assert_eq!(splice_look_light(src, false), src, "off: look_light.wgsl as it is");
        let on = splice_look_light(src, true);
        assert!(!on.contains(HOOK_MARKER) && on.contains("rtg_a =") && on.contains("rtg_c =") && on.contains("rtg_k ="), "on: the hook in the marker's place");
        assert!(on.contains("// sf:RT_SHADOWS+"), "rtg_k write must stay gated behind RT_SHADOWS");
        assert_eq!(src.matches(HOOK_MARKER).count(), 1, "one marker");
        // the hook sits after the last change to the colour, before the return.
        let at = src.find(HOOK_MARKER).unwrap();
        assert!(src[at + HOOK_MARKER.len()..].trim_start().starts_with("return vec4<f32>(lit, alpha);"));
    }

    #[test]
    fn the_gbuffer_holds_what_the_options_use() {
        assert!(gbuffer_layout(false, false, false).is_empty());
        let slots = |gi, refl, shadows| gbuffer_layout(gi, refl, shadows).into_iter().map(|(s, _)| s).collect::<Vec<_>>();
        assert_eq!(slots(true, false, false), [GSlot::A, GSlot::B, GSlot::N]);
        assert_eq!(slots(false, true, false), [GSlot::N, GSlot::C, GSlot::D]);
        assert_eq!(slots(false, false, true), [GSlot::N, GSlot::K]);
        assert_eq!(slots(true, true, false), [GSlot::A, GSlot::B, GSlot::N, GSlot::C, GSlot::D]);
        assert_eq!(slots(true, false, true), [GSlot::A, GSlot::B, GSlot::N, GSlot::K]);
        assert_eq!(slots(false, true, true), [GSlot::N, GSlot::C, GSlot::D, GSlot::K]);
        assert_eq!(slots(true, true, true), [GSlot::A, GSlot::B, GSlot::N, GSlot::C, GSlot::D, GSlot::K]);
        // colour (8B) + six targets = 48 B/px physical storage (`GSlot::D` is Rgba8Unorm 4B)
        // across 7 attachments: safely within Apple TBDR's 8 attachments and 64 B/px budget,
        // and `--play-look` (`gi=false, refl=true, shadows=true`) fits strictly inside 32 B/px!
        let all = gbuffer_layout(true, true, true);
        assert!(1 + all.len() <= 8, "attachments: {}", 1 + all.len());
        let storage_bytes: u32 = 8 + all.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum::<u32>();
        assert_eq!(storage_bytes, 48, "expected 48 B/px physical MRT storage with gi + refl + shadows");
        assert!(storage_bytes <= 64, "{storage_bytes}");
        let play_look = gbuffer_layout(false, true, true);
        let play_look_bytes: u32 = 8 + play_look.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum::<u32>();
        assert_eq!(play_look_bytes, 32, "expected --play-look MRT storage to fit Apple TBDR 32 B/px tile wall");
        let wgpu_cost: u32 = 8 + all.iter().map(|(_, f)| f.target_pixel_byte_cost().unwrap()).sum::<u32>();
        assert!(wgpu_cost <= 64, "wgpu target_pixel_byte_cost {wgpu_cost} exceeds 64 B/px");
        // Non-rt_shadows layouts must omit GSlot::K completely.
        let u = use_wgsl(false, true, false);
        assert!(u.contains("@location(1) n:") && u.contains("@location(3) d:") && !u.contains(" a: vec4") && !u.contains(" k: vec4"));
        let uk = use_wgsl(false, false, true);
        assert!(uk.contains("@location(1) n:") && uk.contains("@location(2) k:") && !uk.contains(" a: vec4") && !uk.contains(" c: vec4"));
        let uall = use_wgsl(true, true, true);
        assert!(uall.contains("@location(6) k:"));
    }

    #[test]
    fn the_view_matches_its_wgsl_struct() {
        let src = shader_source();
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtCompositeView")).expect("RtCompositeView");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        // (without `--interior-pbr` compiled in: the view up to the enclosure's rows, the bytes written)
        assert_eq!(span as usize, std::mem::offset_of!(RtCompositeView, int_origin_extent));
    }

    #[test]
    fn direct_receiver_pt_composite_validates_without_path_trace() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::naga;
        // Standalone PT direct lighting uses the same depth-aware resolve as
        // the path tracer, even when neither GI nor standalone DI is active.
        for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            for rt_gi in [false, true] {
                let f = ShaderFeatures {
                    pt_restir_di: true, path_trace: false, restir_di: false, rt_gi, ..base
                };
                let src = with_shader_features(f, shader_source);
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let bound = |index| module.global_variables.iter().any(|(_, v)| {
                    v.binding.as_ref().is_some_and(|b| b.group == 0 && b.binding == index)
                });
                assert!(bound(18) && bound(19), "missing PT direct radiance or depth");
                assert!(!bound(17), "standalone DI bound alongside PT direct");
            }
        }
    }

    #[test]
    fn restir_di_gbuffer_and_composite_view_match() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let sf_pt = ShaderFeatures {
            path_trace: true,
            restir_di: true,
            sharc: true,
            restir_gi: true,
            pt_specular: true,
            rt_shadows: true,
            cache_precision: true,
            ..ShaderFeatures::ALL
        };
        let compact = compact_diffuse_gbuf(true, true, sf_pt);
        assert!(compact, "realtime-pt must use compact 4 B/px A+B G-buffer");
        let full = gbuffer_layout_full(true, true, true, compact, true);
        assert_eq!(1 + full.len(), 7, "HDR + 6 G-buffer targets (zero GSlot::L overhead)");
        let phys_bytes: u32 = 8 + full.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum::<u32>();
        assert_eq!(phys_bytes, 40, "expected 40 B/px physical MRT storage matching --play-look");
        assert!(phys_bytes <= 64);
        let wgpu_cost: u32 = 8 + full.iter().map(|(_, f)| f.target_pixel_byte_cost().unwrap()).sum::<u32>();
        assert!(wgpu_cost <= 64, "wgpu target_pixel_byte_cost {wgpu_cost} exceeds 64 B/px");

        // Verify byte-exact RtCompositeView span for all 4 (interior_pbr, pt_restir_di) combos.
        for interior_pbr in [false, true] {
            for pt_restir_di in [false, true] {
                let f = ShaderFeatures {
                    interior_pbr,
                    supermarket: interior_pbr,
                    pt_restir_di,
                    path_trace: pt_restir_di,
                    cache_precision: pt_restir_di,
                    ..ShaderFeatures::ALL
                };
                with_shader_features(f, || {
                    let src = shader_source();
                    assert_eq!(src.contains("rc_di_z"), pt_restir_di);
                    assert!(!src.contains("rc_gb_l"), "GSlot::L must be eliminated");
                    let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtCompositeView")).expect("RtCompositeView");
                    let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
                    let expected = std::mem::offset_of!(RtCompositeView, int_origin_extent)
                        + if interior_pbr { 48 } else { 0 }
                        + if pt_restir_di { 16 } else { 0 };
                    assert_eq!(span as usize, expected, "interior_pbr={interior_pbr} pt_restir_di={pt_restir_di}");
                });
            }
        }
    }

    #[test]
    fn clear_water_compiles_the_same_lake_tag_across_the_reflection_passes() {
        use crate::look::{ShaderFeatures, city_shader_source, with_shader_features};
        use wgpu::naga;

        for (clear_water, water_waves, wave_optics) in [
            (false, false, false), (true, false, false), (false, true, false), (true, true, false),
            (false, false, true), (true, false, true), (false, true, true), (true, true, true),
        ] {
            let lake_reflections = clear_water || water_waves;
            for rt_refine in [false, true] {
                let f = ShaderFeatures { clear_water, water_waves, wave_optics, rt_reflect: true, rt_refine, path_trace: rt_refine, ..ShaderFeatures::ALL };
                with_shader_features(f, || {
                    let city = city_shader_source();
                    let trace = crate::rt_reflect::shader_source();
                    let resolve = shader_source();
                    assert_eq!(city.contains("rtg_c.a = -rg_rough"), lake_reflections);
                    assert_eq!(trace.contains("let rough = abs(gc.a)"), lake_reflections);
                    assert_eq!(resolve.contains("s = rc_lake_reflection("), lake_reflections);
                    let residual = lake_reflections && wave_optics;
                    assert_eq!(city.contains("rtg_d = vec4f(rtg_d.r, (scaled - coarse)"), residual);
                    assert_eq!(trace.contains("let lake_xz ="), residual);
                    assert_eq!(resolve.contains("gd.rrra"), residual);
                    for (label, source) in [("city", city), ("trace", trace), ("resolve", resolve)] {
                        let m = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&m)
                            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
                    }
                });
            }
        }
    }

    #[test]
    fn clear_water_gpu_reconstructs_odd_rows_without_bank_or_other_lake() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::util::{DeviceExt, TextureDataOrder};

        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP clear_water GPU resolve: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let d = &ctx.device;
        // Supply a tiny camera in shader code. Run the actual resolve against
        // three textures, without a city, an acceleration structure or ray queries.
        let f = ShaderFeatures { clear_water: true, rt_reflect: true, ..ShaderFeatures::NONE };
        let mut src = with_shader_features(f, shader_source)
            .replace("@group(0) @binding(0) var<uniform> look:", "var<private> look:")
            .replace("@group(0) @binding(1) var<uniform> rc_view:", "var<private> rc_view:");
        src += r#"
@group(0) @binding(16) var<storage, read_write> samples: array<vec4f, 9>;
@compute @workgroup_size(3, 3)
fn check_lake(@builtin(global_invocation_id) id: vec3u) {
    rc_view.size = vec4f(2, 2, 4, 4);
    // Rows 0, 1 and 2 have slopes -1/128, -2/128 and -3/128. A level
    // lake 1.5 m below the eye intersects them at 192, 96 and 64 m.
    look.cam_fwd = vec4f(0, 0, 1, 0);
    look.inv_view_proj = mat4x4f(vec4f(2, 0, 0, 0), vec4f(0, 2, 0, 0),
                                 vec4f(0, 0, 128, 0), vec4f(0, -2.5, 0, 1));
    let s = rc_lake_reflection(vec2i(id.xy), -1.5);
    samples[3u * id.y + id.x] = vec4f(s.v.rgb, s.w);
}
"#;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lake resolve"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("check_lake"), compilation_options: Default::default(), cache: None,
        });
        let texture = |side, pixels: &[[f32; 4]]| {
            let data: Vec<_> = pixels.iter().map(|p| p.map(crate::ambient_bake::f16_bits)).collect();
            let desc = wgpu::TextureDescriptor {
                label: None, size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
            };
            d.create_texture_with_data(&ctx.queue, &desc, TextureDataOrder::MipMajor, bytemuck::cast_slice(&data)).create_view(&Default::default())
        };
        let mut tags = [[0.0, 0.0, 0.0, -0.05]; 16];
        tags[2][3] = 0.05; // top right is a bank at the exact same height
        let c = texture(4, &tags);
        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        let reflected = texture(2, &[red, green, blue, green]);
        let depth = texture(2, &[[192.0; 4], [192.0; 4], [64.0; 4], [128.0; 4]]); // lower right is water 3 m below the eye
        let size = 9 * 16;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&c) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&reflected) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding: 16, resource: out.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        ctx.queue.submit([enc.finish()]);
        let got: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let middle = [0.5, 0.0, 0.5, 1.0];
        let none = [0.0; 4];
        assert_eq!(got, [red, red, none, middle, middle, none, blue, blue, none]);
    }

    #[test]
    fn restir_gpu_keeps_single_dim_taps_and_ignores_inactive_texels() {
        // Inject one lit texel into an otherwise black, valid DI buffer. The
        // last row/column of a larger allocation can still hold stale light.
        let shader = crate::wgsl!("rt_composite.wgsl");
        let start = shader.find("fn rc_di_taps(").unwrap();
        let check = shader.find("fn rc_di_has_light(").unwrap();
        let end = check + shader[check..].find("\n}").unwrap() + 2;
        let body = shader[start..end].replace("textureLoad(rc_restir_di, ", "read_di(");
        let mut src = String::from(r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
var<private> lit: vec2i;
fn read_di(q: vec2i, level: i32) -> vec4f {
    return vec4f(0., 0., select(0., 0.0001, all(q == lit)), 1.);
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    lit = vec2i(i32(id.x % 3u), i32(id.x / 3u));
    let size = vec2i(2);
    results[2u * id.x] = select(vec4f(0.), vec4f(1.), vec4<bool>(
        rc_di_has_light(rc_di_taps(vec2i(1, 1), size)), rc_di_has_light(rc_di_taps(vec2i(2, 1), size)),
        rc_di_has_light(rc_di_taps(vec2i(1, 2), size)), rc_di_has_light(rc_di_taps(vec2i(2, 2), size))));
    results[2u * id.x + 1u] = vec4f(0.);
}
"#);
        src.push_str(&body);
        crate::cache_visibility_test::validate(&src);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 9, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            for (j, &got) in row[..4].iter().enumerate() {
                let inside = (j % 2..2).contains(&(i % 3)) && (j / 2..2).contains(&(i / 3));
                assert_eq!(got, u8::from(inside) as f32, "light {i}, pixel {j}");
            }
        }
    }

    /// (`--path-trace`) The path tracer's composite (`// sf:PATH_TRACE`) is compiled in only with
    /// its switch: without it the composite is the one-bounce GI's; with it (alone or beside
    /// `--rt-gi`) the composite and the city's G-buffer validate.
    #[test]
    fn path_trace_composite_only_with_its_switch() {
        let validate = |label: &str, src: &str| {
            let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        for f in [crate::look::ShaderFeatures::NONE, crate::look::ShaderFeatures::ALL] {
            assert!(!f.path_trace, "no preset compiles the path tracer in");
            let off = crate::look::with_shader_features(crate::look::ShaderFeatures { rt_gi: true, ..f }, shader_source);
            assert!(!off.contains("rc_upsample_pt") && !off.contains("misc.x > 1.5"), "off: no trace of the path tracer");
            validate("composite (off)", &off);
            for rt_gi in [false, true] {
                crate::look::with_shader_features(crate::look::ShaderFeatures { path_trace: true, rt_gi, ..f }, || {
                    let on = shader_source();
                    assert!(on.contains("fn rc_upsample_pt") && on.contains("misc.x > 1.5"), "on: the path tracer's composite");
                    validate("composite (on)", &on);
                    let city = crate::look::city_shader_source();
                    assert!(city.contains("fn fs_rtg") && city.contains("rtg_a = vec4"), "on: the city writes the G-buffer the path tracer reads");
                    validate("city (on)", &city);
                });
            }
        }
    }

    /// Every lit pipeline's shader as composed with the options off is, after
    /// translation to Metal, the shader of the frame before the options
    /// existed: the composition differs from the old one only by the hook's
    /// marker comment, which the front end drops (`--no-rt-gi --no-rt-reflect`
    /// is today's frame byte for byte at the shader level; the layouts and the
    /// device features are unchanged without them, see `GpuContext::ray_query`).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_shaders_without_the_options_translate_as_before() {
        use wgpu::naga;
        let msl = |label: &str, src: &str| -> String {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default()).unwrap_or_else(|e| panic!("{label}: {e:?}")).0
        };
        for (name, f) in [("none", crate::look::ShaderFeatures::NONE), ("all", crate::look::ShaderFeatures::ALL)] {
            crate::look::with_shader_features(f, || {
                let variants = [
                    ("city", crate::look::city_shader_source()),
                    ("far layer", crate::look::city_shader_source_far()),
                    ("props", crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false)),
                ];
                for (label, src) in variants {
                    assert!(src.contains(HOOK_MARKER) && !src.contains("rtg_a") && !src.contains("fs_rtg"), "{name} {label}: no trace of the options");
                    let old = src.replacen(&format!("{HOOK_MARKER}\n"), "", 1);
                    assert_ne!(old, src);
                    assert_eq!(msl(label, &src), msl(label, &old), "{name} {label}: the Metal shader is the old one");
                }
            });
        }
        // with an option, the hook, the G-buffer's values and their entry point are in.
        for f in [crate::look::ShaderFeatures::NONE, crate::look::ShaderFeatures::ALL] {
            for (gi, refl, shad) in [(true, false, false), (false, true, false), (false, false, true), (true, true, false), (true, true, true)] {
                crate::look::with_shader_features(crate::look::ShaderFeatures { rt_gi: gi, rt_reflect: refl, rt_shadows: shad, ..f }, || {
                    for (label, src) in [("city", crate::look::city_shader_source()), ("far layer", crate::look::city_shader_source_far())] {
                        assert!(src.contains("rtg_a = vec4") && src.contains("fn fs_rtg"), "{label}");
                        if label == "city" {
                            assert_eq!(src.contains("rtg_k = lk_rt_k;"), shad, "{label} shad={shad}");
                        } else {
                            assert!(!src.contains("rtg_k = lk_rt_k;"), "far layer must strip RT_SHADOWS");
                        }
                        msl(label, &src);
                    }
                });
            }
        }
    }

    #[test]
    fn glass_and_shadow_composite_contract_and_variants_validate() {
        assert!(HOOK.contains("normalize(lk_rt_n) * 0.5 + 0.5, select(0.67, 1.0, lk_rt_is_glass)"), "HOOK must encode bowed glass normal + 0.67/1.0 glass flag");
        for rt_refine in [false, true] {
            for interior_pbr in [false, true] {
                for rt_shadows in [false, true] {
                    let f = crate::look::ShaderFeatures {
                        rt_reflect: true,
                        rt_shadows,
                        rt_refine,
                        supermarket: interior_pbr,
                        interior_pbr,
                        ..crate::look::ShaderFeatures::NONE
                    };
                    let src = crate::look::with_shader_features(f, shader_source);
                    assert!(src.contains("rc_glass_refl") && src.contains("RC_GLASS_ALPHA"), "missing 1:1 full-res glass composite path");
                    assert!(src.contains("rc_gb_k") && src.contains("rc_shadow") && src.contains("rc_shadow_z") && src.contains("rc_upsample_shadow"), "missing primary RT shadow composite path");
                    assert!(src.contains("min(vis_rt_opaque, vis_csm)"), "missing CSM lacy foliage preservation in shadow composite");
                    assert!(src.contains("smoothstep(85.0, 130.0, s.v.g)"), "missing all-tier distant-blocker coherence guard in shadow composite");
                    let m = wgpu::naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr} rt_shadows={rt_shadows}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr} rt_shadows={rt_shadows}: {e:?}"));
                }
            }
        }
    }

    #[test]
    fn radiance_cache_composite_and_standalone_gbuf_validate() {
        for (name, f) in [
            ("rc_only", crate::look::ShaderFeatures { radiance_cache: true, ..crate::look::ShaderFeatures::NONE }),
            ("rc_rt_gi", crate::look::ShaderFeatures { radiance_cache: true, rt_gi: true, ..crate::look::ShaderFeatures::NONE }),
            (
                "rc_play_hybrid",
                crate::look::ShaderFeatures {
                    radiance_cache: true,
                    hybrid_reflect: true,
                    glass_rt: true,
                    interior_volumes: true,
                    station_patina: true,
                    rt_refine: true,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
        ] {
            crate::look::with_shader_features(f, || {
                let comp_src = shader_source();
                assert!(comp_src.contains("rc_sample_irradiance"), "{name}: missing DDGI lookup");
                let m = wgpu::naga::front::wgsl::parse_str(&comp_src)
                    .unwrap_or_else(|e| panic!("{name}: composite parse:\n{}", e.emit_to_string(&comp_src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{name}: composite validate: {e:?}"));

                let city_src = ensure_rt_gbuf_wgsl(
                    crate::look::city_shader_source(),
                    f.rt_gi,
                    f.rt_reflect || f.glass_rt,
                    f.rt_shadows,
                );
                assert!(city_src.contains("fn fs_rtg"), "{name}: missing fs_rtg entry point");
                if !f.rt_gi {
                    assert!(city_src.contains("out.a = vec4<f32>(rc_a_e / (rc_a_e + vec3<f32>(1.0)), 1.0);"), "{name}: standalone RC should use 10-bit Reinhard A packing");
                    assert!(city_src.contains("out.b = vec4<f32>(rtg_b.rgb * 3.0, rtg_b.a);"), "{name}: standalone RC should use 3x compact B packing");
                } else {
                    assert!(city_src.contains("out.a = rtg_a;"), "{name}: rt_gi should keep raw f16 A export");
                }
                let cm = wgpu::naga::front::wgsl::parse_str(&city_src)
                    .unwrap_or_else(|e| panic!("{name}: city parse:\n{}", e.emit_to_string(&city_src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&cm)
                    .unwrap_or_else(|e| panic!("{name}: city validate: {e:?}"));
            });
        }
        // Validate compact standalone DDGI G-buffer formats (8 B/px A+B vs 16 B/px) and half-res DDGI compute shader.
        let compact = gbuffer_layout_for(true, false, false, true);
        assert_eq!(compact, vec![(GSlot::A, wgpu::TextureFormat::Rgb10a2Unorm), (GSlot::B, wgpu::TextureFormat::Rgba8Unorm), (GSlot::N, wgpu::TextureFormat::Rgb10a2Unorm)]);
        let eval_src = rc_eval_half_shader_source();
        let em = wgpu::naga::front::wgsl::parse_str(&eval_src)
            .unwrap_or_else(|e| panic!("rc_eval_half parse:\n{}", e.emit_to_string(&eval_src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&em)
            .unwrap_or_else(|e| panic!("rc_eval_half validate: {e:?}"));
    }

    #[test]
    fn underwater_gi_atten_composite_gating_and_validation() {
        for (name, f) in [
            ("rc_only_uw_off", crate::look::ShaderFeatures { radiance_cache: true, underwater_gi_atten: false, ..crate::look::ShaderFeatures::NONE }),
            ("rc_only_uw_on", crate::look::ShaderFeatures { radiance_cache: true, underwater_gi_atten: true, ..crate::look::ShaderFeatures::NONE }),
            ("rt_gi_uw_on", crate::look::ShaderFeatures { rt_gi: true, underwater_gi_atten: true, ..crate::look::ShaderFeatures::NONE }),
            ("pt_uw_on", crate::look::ShaderFeatures { path_trace: true, underwater_gi_atten: true, ..crate::look::ShaderFeatures::NONE }),
            (
                "unified_play_look",
                crate::look::ShaderFeatures {
                    radiance_cache: true,
                    underwater_gi_atten: true,
                    interior_volumes: true,
                    rt_reflect: true,
                    glass_rt: true,
                    rt_refine: true,
                    surface_lighting: true,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
            (
                "realtime_gi_play_look",
                crate::look::ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    underwater_gi_atten: true,
                    hybrid_reflect: true,
                    interior_volumes: true,
                    station_patina: true,
                    rt_reflect: true,
                    glass_rt: true,
                    rt_shadows: true,
                    rt_refine: true,
                    surface_lighting: true,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
        ] {
            crate::look::with_shader_features(f, || {
                let src = shader_source();
                assert_eq!(src.contains("fn rc_underwater_gi_atten("), f.underwater_gi_atten, "{name}: underwater GI helper gating");
                if f.rt_gi && f.radiance_cache {
                    assert!(src.contains("var rt_gi_applied = false;"), "{name}: missing hybrid rt_gi_applied no-double-count guard");
                    assert!(src.contains("!rt_gi_applied && rc_view.misc.x <= 1.5"), "{name}: missing DDGI silhouette fallback guard");
                }
                let m = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{name}: parse:\n{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{name}: validate: {e:?}"));
            });
        }
    }

    #[test]
    fn restir_di_composite_and_city_gating_validate() {
        let check = |label: &str, src: &str| {
            let m = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label}: parse:\n{}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: validate: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                wgpu::naga::back::msl::write_string(&m, &info, &opts, &wgpu::naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("{label}: Metal MSL failed: {e:?}"));
            }
            let _ = info;
        };

        // Off-state: zero ReSTIR DI code in composite or city shaders.
        for (name, f) in [("off_none", crate::look::ShaderFeatures::NONE), ("off_all", crate::look::ShaderFeatures::ALL)] {
            crate::look::with_shader_features(f, || {
                let comp = shader_source();
                assert!(!comp.contains("rc_restir_di") && !comp.contains("rc_upsample_restir"), "{name}: unexpected ReSTIR DI code in off-state composite");
                let city = crate::look::city_shader_source();
                assert!(!city.contains("rdi_diff") && !city.contains("rdi_skip"), "{name}: unexpected ReSTIR DI code in off-state city shader");
            });
        }

        // On-state variants: standalone ReSTIR DI (compact G-buffer), +DDGI, +RT-GI, +full play-look.
        for (name, f) in [
            ("restir_only", crate::look::ShaderFeatures { restir_di: true, ..crate::look::ShaderFeatures::NONE }),
            ("restir_rc", crate::look::ShaderFeatures { restir_di: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE }),
            ("restir_rt_gi", crate::look::ShaderFeatures { restir_di: true, rt_gi: true, ..crate::look::ShaderFeatures::NONE }),
            (
                "restir_full",
                crate::look::ShaderFeatures {
                    restir_di: true,
                    radiance_cache: true,
                    rt_gi: true,
                    rt_reflect: true,
                    glass_rt: true,
                    rt_shadows: true,
                    rt_refine: true,
                    interior_volumes: true,
                    supermarket: true,
                    interior_pbr: true,
                    garage_lights: true,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
        ] {
            crate::look::with_shader_features(f, || {
                let comp = shader_source();
                assert!(comp.contains("rc_restir_di") && comp.contains("fn rc_upsample_restir"), "{name}: missing ReSTIR DI composite path");
                check(&format!("{name} composite"), &comp);

                let city = ensure_rt_gbuf_wgsl(
                    crate::look::city_shader_source(),
                    f.rt_gi,
                    f.rt_reflect || f.glass_rt,
                    f.rt_shadows,
                );
                assert!(city.contains("fn fs_rtg") && city.contains("rdi_diff"), "{name}: missing fs_rtg or rdi_diff");
                if !f.rt_gi {
                    assert!(city.contains("out.b = vec4<f32>(rtg_b.rgb * 3.0, rtg_b.a);"), "{name}: standalone ReSTIR DI should use compact G-buffer");
                }
                check(&format!("{name} city"), &city);
            });
        }
    }
}

#[cfg(test)]
mod market_view_tests {
    /// (`--interior-pbr`) The composite's view with the enclosure's rows is the shader's; the rows last.
    #[test]
    fn the_view_is_the_shaders() {
        let f = crate::look::ShaderFeatures { supermarket: true, interior_pbr: true, ..crate::look::ShaderFeatures::ALL };
        let src = crate::look::with_shader_features(f, super::shader_source);
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtCompositeView")).expect("RtCompositeView");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<super::RtCompositeView>());
        assert_eq!(std::mem::offset_of!(super::RtCompositeView, int_origin_extent) + 48, std::mem::size_of::<super::RtCompositeView>());
    }
}
