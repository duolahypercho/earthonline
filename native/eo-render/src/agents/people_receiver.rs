//! Opaque person commands can use the same current-frame depth, normal,
//! diffuse and reflection targets as the city. The hero, transparencies,
//! bores and contact passes keep their dedicated paths.
use super::{AgentPipes, people_ranges::Ranges};
use std::{ops::Range, sync::Arc};

pub const SWITCHES: [&str; 2] = ["--rt-people-receivers", "--no-rt-people-receivers"];

fn requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|s| match s.as_str() {
        "--rt-people-receivers" => Some(true),
        "--no-rt-people-receivers" => Some(false),
        _ => None,
    }).unwrap_or(false)
}

#[cfg(test)]
thread_local! {
    static SETTING: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static MATERIAL_SAMPLES_SETTING: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_setting<T>(on: bool, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) { SETTING.set(self.0); }
    }
    let _reset = Reset(SETTING.replace(Some(on)));
    f()
}

#[cfg(test)]
pub(crate) fn with_material_samples_setting<T>(on: bool, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) { MATERIAL_SAMPLES_SETTING.set(self.0); }
    }
    let _reset = Reset(MATERIAL_SAMPLES_SETTING.replace(Some(on)));
    f()
}

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = SETTING.get() { return on; }
    requested(crate::rt_gi::process_args())
}

// Standalone DI consumes A/B/N. Only the traced-reflection path
// transfers C/D out of the material. Path tracers keep their own layout.
pub(super) fn supports(f: &crate::look::ShaderFeatures) -> bool {
    f.physical_materials && (f.restir_di || (f.rt_gi && f.rt_reflect))
        && !f.pt_specular && !f.path_trace && !f.pt_restir_di
}

pub(super) struct Receiver {
    pub(super) pipe: wgpu::RenderPipeline,
    /// (`--agents-depth-first`) the depth of their solid part.
    pub(super) depth: Option<wgpu::RenderPipeline>,
    /// (`--agent-shaders-by-kind`) the same compiled for the early ranges' bodies.
    pub(super) by_kind: Option<super::by_kind::Pair>,
    pub(super) ranges: Arc<Ranges>,
    pub(super) submitted: std::sync::atomic::AtomicU32,
}

// The skin terminator adds a signed correction to the key,
// bounded by the light actually present. A saturated channel scales the
// existing light. The tear film and the station override mix in a second
// source. Scale the subtracted terms and their replacements together.
const MATERIAL_KEEP: &str = r#"
fn ag_receiver_keep(k: vec3f) {
    rtg_a = vec4f(rtg_a.rgb * k, rtg_a.a);
    rtg_b = vec4f(rtg_b.rgb * k, rtg_b.a);
    rtg_c = vec4f(rtg_c.rgb * k, rtg_c.a);
    rtg_d = vec4f(rtg_d.rgb * k, rtg_d.a);
}
"#;

fn source(people: &str) -> anyhow::Result<String> {
    // Reuse the opaque-agent hook so the generic lamp diffuse belongs to
    // precisely one path. The key, thin lobes and mapped local supplements
    // stay in ag_shade. Rail riders return before look_light, leaving the
    // shared receiver outputs at the zero values from rtg_init.
    for marker in [crate::rt_composite::HOOK_MARKER, "// CAR_DI_COVERAGE", "// CAR_DI_LAMP"] {
        anyhow::ensure!(people.matches(marker).count() == 1, "missing or ambiguous lighting hook {marker}");
    }
    let src = super::people_opaque_receiver_source(people, "AgOut", "ag_shade(in)"); // no vehicle, so no `--car-wear` entry
    finish_source(people, src)
}

fn finish_source(people: &str, mut src: String) -> anyhow::Result<String> {
    let clustered = src.contains("fn cl_export(");
    let mut inject = |needle: &str, replacement: &str| -> anyhow::Result<()> {
        anyhow::ensure!(src.matches(needle).count() == 1, "missing or ambiguous people hook {needle}");
        src = src.replacen(needle, replacement, 1);
        Ok(())
    };
    let f = crate::look::shader_features();
    // In RGB10A2, class 1 identifies a moving person, 2 generic opaque,
    // 3 glass and 0 no primary response. Mark only opaque winners. An
    // interior wrist, eye or accessory is never a polished floor tile.
    inject("out.n = rtg_n;",
        "out.n = vec4f(rtg_n.xyz, select(rtg_n.a, 1. / 3., rtg_n.a == 0.67));")?;
    if f.garage_lights {
        // Mirror look_light's enclosure test, including the lighter
        // eye-based variant used in large Metal person pipelines.
        let covered = "(GL_ENCLOSURE || (SF_REF_LOOKDEV && GL_ENCLOSURE_EYE)) && gl_e < 0.99";
        inject("rg_gl_skip = GL_ENCLOSURE && gl_e < 0.99;",
            &format!("rg_gl_skip = {covered};"))?;
        if f.restir_di && !f.pt_restir_di {
            inject("ag_trace_diffuse = ag_trace_diffuse && !(GL_ENCLOSURE && gl_e < 0.99);",
                &format!("ag_trace_diffuse = ag_trace_diffuse && !({covered});"))?;
        }
    }
    if people.contains("IV_DEPTH_HAZE") && people.contains("let iv_dist = length(world - look.cam_pos.xyz);") {
        // The fog value already published for person-specific terms
        // remains intact. Only scale the hook's raster and trace shares.
        let haze = "lit = mix(lit, iv_haze_of(iv, world.y).rgb, clamp(iv_h, 0.0, 0.72));";
        inject(haze, &format!("{haze}\n        fog = mix(fog, 1.0, clamp(iv_h, 0.0, 0.72));"))?;
    }
    let groom = "c = vec4f(mix(look.fog_color.xyz * lk_fog_out, c.rgb, keep), c.a);";
    inject(groom, &format!("ag_receiver_keep(vec3f(keep));\n        {groom}"))?;
    inject("return lit + max(-0.24*lit, 0.83*redistributed);", r#"let change = 0.83 * redistributed;
ag_receiver_keep(select(vec3f(1.), vec3f(0.76), change < -0.24 * lit));
return lit + max(-0.24 * lit, change);"#)?;
    inject("c = vec4(mix(c.rgb, film, 0.30 * exposed * fresnel), c.a);",
        r#"ag_receiver_keep(vec3f(1. - 0.30 * exposed * fresnel));
    c = vec4(mix(c.rgb, film, 0.30 * exposed * fresnel), c.a);"#)?;
    // The measured foot patch replaced the original ground lobe. Count
    // the signed change after clamping as part of the indirect light the
    // composite removes. A and B are both float16 on this path.
    let bounce = "c = vec4<f32>(max(c.rgb + pb_person(g, in.world, ag_agents[in.agent].pos) * (1.0 - lk_fog_out), vec3<f32>(0.0)), c.a);";
    inject(bounce, &format!(r#"let before_ground = c.rgb;
        {bounce}
        if (any(rtg_b.rgb > vec3f(0.))) {{
            rtg_a = vec4f(rtg_a.rgb + (c.rgb - before_ground) * lk_portal_weight, rtg_a.a);
        }}"#))?;
    let station = "c = vec4<f32>(mix(c.rgb, diff_c + spec_c + g.m.emissive.rgb, sub_w), c.a);";
    inject(station, &format!("ag_receiver_keep(vec3f(1. - sub_w));\n                {station}"))?;
    if clustered {
        // Only this opaque people module can claim class 4. Keep the saved
        // lamp addend in step with each channel of the physical material.
        inject("cl_export(out.n, out.b, 3u);", "cl_export(out.n, out.b, 4u);")?;
        src.push_str(&clustered_material_keep());
    } else {
        src.push_str(MATERIAL_KEEP);
    }
    if f.rt_shadows && material_samples_requested() {
        material_samples(&mut src)?;
    }
    Ok(src)
}

pub(crate) fn clustered_material_keep() -> String {
    MATERIAL_KEEP.replacen("rtg_a =", "cl_base *= k;\n    rtg_a =", 1)
}

fn material_samples_requested() -> bool {
    #[cfg(test)]
    if let Some(on) = MATERIAL_SAMPLES_SETTING.get() { return on; }
    std::env::var("EO_PLAYER_MATERIAL_TAPS").as_deref() == Ok("1")
        && samples_enabled(crate::rt_gi::process_args())
        && std::env::var_os("EO_LIGHT_SAMPLES").is_some()
}

fn samples_enabled(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        "--light-samples" => Some(true),
        "--no-light-samples" => Some(false),
        _ => None,
    }).unwrap_or(false)
}

// Only the early opaque person receiver owns this hook. Its direct sun
// remains forward shaded. K is zero and the composite reads it with one
// textureLoad, using max(rgb,0) and clamp(alpha,0,1). In an explicit
// sample run, encode the winning player's material in four strictly
// negative finite half values. Keep any real direct response untouched.
fn material_samples(src: &mut String) -> anyhow::Result<()> {
    let mut insert = |anchor: &str, extra: &str| -> anyhow::Result<()> {
        anyhow::ensure!(src.matches(anchor).count() == 1, "ambiguous person material sample at {anchor}");
        *src = src.replacen(anchor, &format!("{anchor}\n{extra}"), 1);
        Ok(())
    };
    insert("var<private> lk_key_vis: f32;", "var<private> sample_key_evaluated: bool;")?;
    insert("lk_key_vis = kv.x * kv.y * kv.z;", "        sample_key_evaluated = true;")?;
    insert("@location(5) @interpolate(flat) agent: u32,",
        "    @location(10) @interpolate(flat) sample_role: u32,")?;
    insert("out.agent = pose.agent;", &format!("    out.sample_role = (tag >> {}u) & 15u;", eo_agents::VERTEX_ROLE_SHIFT))?;
    insert("var c = look_light(g.s, g.m, g.v, in.world, sh_ng, 0u);", &format!(r#"
    if (is_person && (ag_agents[in.agent].flags & AG_PLAYER) != 0u && rtg_n.a == 0.67
        && all(rtg_k == vec4f(0.)) && all(g.s.albedo >= vec3f(0.)) && all(g.s.albedo <= vec3f(1.))
        && g.s.ao >= 0. && g.s.ao <= 1. && lk_key_vis >= 0. && lk_key_vis <= 1.) {{
        // Ten-bit square-root pigment, source vertex and atlas role nibbles,
        // BRDF class, material AO and the actual key visibility (8 bits each).
        let pigment = vec3u(round(1023. * sqrt(g.s.albedo)));
        // Zero distinguishes an unevaluated key from a fully shadowed key.
        let key_vis = select(0u, 1u + u32(round(254. * lk_key_vis)), sample_key_evaluated);
        let atlas_role = (g.m.flags >> {}u) & 15u;
        let bits = vec4u(0x8800u) + vec4u(pigment.r | (in.sample_role << 10u),
            pigment.g | (atlas_role << 10u),
            pigment.b | ((person_class & 3u) << 10u) | ((key_vis & 3u) << 12u),
            (key_vis >> 2u) | (u32(round(255. * g.s.ao)) << 6u));
        rtg_k = vec4f(unpack2x16float(bits.x | (bits.y << 16u)),
                      unpack2x16float(bits.z | (bits.w << 16u)));
    }}"#, eo_agents::M_PERSON_ROLE_SHIFT))
}

impl Receiver {
    pub(super) fn build(pipes: &AgentPipes, people: &str, ranges: &Arc<Ranges>,
        facts: Option<super::by_kind::Facts>) -> Option<Self> {
        let d = &pipes.device;
        let build = crate::pipeline_threads::checked(d, || {
            let shader = source(people)?;
            let module = crate::pipeline_threads::module(d, Some(super::draw_module_label()), &shader);
            let pipe = pipes.make_for_targets(&pipes.layout, &module, "agent-people-receiver",
                "fs_rtg", false, &crate::rt_composite::receiver_targets());
            let depth = super::depth_first::wanted().then(|| pipes.make_solid_depth(&pipes.layout, &shader, "agent-people-receiver-depth"));
            let by_kind = facts.and_then(|f| super::by_kind::people(&shader, f))
                .and_then(|by| pipes.make_receiver_by_kind(&pipes.layout, &by, "agent-people-receiver"));
            Ok(Self { pipe, depth, by_kind, ranges: Arc::clone(ranges), submitted: 0.into() })
        });
        match build {
            Ok(ready) => Some(ready),
            Err(e) => {
                eprintln!("people receivers unavailable, keeping the full forward draw: {e:#}");
                None
            }
        }
    }
}

pub(super) fn draw(pass: &mut wgpu::RenderPass<'_>, cmds: &wgpu::Buffer, runs: &[Range<u32>]) -> u32 {
    let mut n = 0;
    for r in runs {
        let count = r.end - r.start;
        pass.multi_draw_indexed_indirect(cmds, u64::from(r.start) * super::DRAW_ARGS_BYTES, count);
        n += count;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustered_reference_compiles_the_opaque_people_module() {
        use crate::{agents, light_samples::clustered, look::{ShaderFeatures, with_shader_features}};
        let f = ShaderFeatures {
            physical_materials: true, rt_gi: true, rt_reflect: true, rt_shadows: true,
            phys_sky: true, surface_lighting: true, source_lighting: true,
            ..ShaderFeatures::NONE
        };
        agents::with_npc_realism_test_lock(|| with_shader_features(f, || {
            let shading = "const SF_PEOPLE_SHADING: bool = true;\nconst SF_PEOPLE_BOUNCE: bool = true;\nconst SF_PEOPLE_LAMPS: bool = true;";
            let people = agents::people_source(f, shading, false, true, false);
            let raw = agents::people_opaque_receiver_source(&people, "AgOut", "ag_shade(in)");
            let proof = finish_source(&people, clustered::instrument(raw, 3)).unwrap();
            let module = wgpu::naga::front::wgsl::parse_str(&proof).unwrap();
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all(),
            ).validate(&module).unwrap();
            let entry = module.entry_points.iter().position(|e| e.name == "fs_rtg").unwrap();
            let (buffer, _) = module.global_variables.iter().find(|(_, v)|
                v.binding.is_some_and(|b| b.group == 1 && b.binding == 33)).unwrap();
            assert!(info.get_entry_point(entry)[buffer].intersects(
                wgpu::naga::valid::GlobalUse::WRITE | wgpu::naga::valid::GlobalUse::ATOMIC
            ));
        }));
    }

    #[test]
    fn keep_forward_shading_without_both_opaque_trace_lobes() {
        use crate::look::ShaderFeatures;
        let both = ShaderFeatures {
            physical_materials: true, rt_gi: true, rt_reflect: true, ..ShaderFeatures::NONE
        };
        assert!(supports(&both));
        for unsupported in [
            ShaderFeatures { rt_gi: false, ..both },
            ShaderFeatures { rt_reflect: false, glass_rt: true, ..both },
            ShaderFeatures { physical_materials: false, ..both },
            ShaderFeatures { path_trace: true, ..both },
            ShaderFeatures { pt_specular: true, ..both },
            ShaderFeatures { pt_restir_di: true, ..both },
        ] { assert!(!supports(&unsupported)); }
    }

    #[test]
    fn standalone_direct_supports_people_without_reflection_targets() {
        use crate::look::ShaderFeatures;
        let direct = ShaderFeatures { physical_materials: true, restir_di: true, ..ShaderFeatures::NONE };
        for gi in [false, true] {
            for reflection in [false, true] {
                let f = ShaderFeatures { rt_gi: gi, rt_reflect: reflection, ..direct };
                assert!(supports(&f));
                assert!(!supports(&ShaderFeatures { physical_materials: false, ..f }));
                assert!(!supports(&ShaderFeatures { pt_specular: true, ..f }));
                assert!(!supports(&ShaderFeatures { pt_restir_di: true, ..f }));
                assert!(!supports(&ShaderFeatures { path_trace: true, ..f }));
            }
        }
    }

    #[test]
    fn explicit_request_respects_rollback() {
        let [on, off] = SWITCHES;
        assert!(!requested(&[]));
        assert!(!requested(&["--lumen".into(), "--rt-gi".into()]));
        assert!(requested(&[off.into(), on.into()]));
        assert!(!requested(&[on.into(), off.into()]));
        assert!(with_setting(true, || {
            assert!(!with_setting(false, enabled));
            enabled()
        }));
    }
}

#[cfg(test)]
mod permutations;
