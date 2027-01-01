//! The VT writer retains material selection, derivatives, discards and
//! ownership. The reader uses the same page addresses and omits exactly
//! the two feedback increments. Validate generated stages before use.
use wgpu::naga;

pub(crate) mod batch;

pub(crate) const WRITES: &str = "        if (mip == level) {
            atomicAdd(&vt_materials.counts[id], 1u);
            if (entry == 0u) { atomicAdd(&vt_materials.counts[VT_COUNT], 1u); }
        }";
/// Props and agents: the request waits for the fragment's own tests.
pub(super) const REMEMBER: &str = "        if (mip == level) { vt_remember(id, entry); }";

fn specialize_votes(source: String, votes: &str) -> String {
    assert_eq!(
        source.matches(WRITES).count(),
        1,
        "unknown VT lookup source"
    );
    source.replacen(WRITES, votes, 1)
}

pub(crate) fn no_feedback(source: String) -> String {
    specialize_votes(source, "")
}

/// Use exactly the city's lookup, physical atlas, derivatives and filtering.
/// These lists have a final alpha/fade/hole test, so hold their requests
/// privately until the owning fragment survives.
pub(crate) fn instance_shader() -> String {
    let mut src = specialize_votes(super::shader(), REMEMBER);
    src.push_str(crate::wgsl!("instance_feedback.wgsl"));
    src
}

/// The writer evaluates the original material branches and derivatives. Change
/// only the terminal lighting call and G-buffer export. In particular, keep the
/// same entry arguments, Nanite ownership test, discard sites and rtg_init.
pub(crate) fn feedback_only(mut source: String) -> String {
    let (module, info) = validated(&source);
    let (light, _) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some("look_light"))
        .expect("city lighting");
    let uses = &info[light];
    assert!(!uses.may_kill, "lighting can discard");
    for (h, v) in module.global_variables.iter() {
        if v.binding.is_some() {
            assert!(
                !uses[h].intersects(naga::valid::GlobalUse::WRITE | naga::valid::GlobalUse::ATOMIC),
                "lighting writes shared state"
            );
        }
    }
    // Prove that the sole terminal lighting call cannot issue VT requests.
    // Its private outputs and return value are only used to export color.
    let terminal = "let lit = look_light(s, m, v, in.world, n_light, in.object);";
    assert_eq!(source.matches(terminal).count(), 1);
    source = source.replacen(terminal, "let lit = vec4f(0.);", 1);
    let start = source.find("fn fs_rtg(").expect("city fragment");
    let target = " -> RtgOut {";
    let at = start + source[start..].find(target).expect("RT outputs");
    assert!(!source[start..at].contains('{'));
    source.replace_range(at..at + target.len(), " {");
    let export = "let shaded = shade(in);\n    return rtg_pack(shaded);";
    assert_eq!(source.matches(export).count(), 1);
    let at = start + source[start..].find(export).expect("RT entry exports");
    source.replace_range(at..at + export.len(), "_ = shade(in);");
    source
}

fn validated(source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(source).expect("VT city WGSL");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("city probe validation");
    (module, info)
}

fn verify_feedback(source: &str) {
    // Also validate a copy with both counter increments removed, to reject
    // any other storage effects without modifying the submitted writer.
    let batched = source.contains("fn vt_submit_run(");
    if batched {
        verify(&batch::without_writes(source));
    } else {
        verify_original(source);
    }
    let (module, info) = validated(source);
    if batched {
        batch::verify_exits(&module, "fs_rtg");
        let vertex = module.entry_points.iter().position(|e| e.name == "vs").expect("city vertex");
        for (h, var) in module.global_variables.iter() {
            if var.binding.is_some() {
                assert!(!info.get_entry_point(vertex)[h]
                    .intersects(naga::valid::GlobalUse::WRITE | naga::valid::GlobalUse::ATOMIC),
                    "unexpected storage effects in batched vertex shader");
            }
        }
    }
    let (i, entry) = module
        .entry_points
        .iter()
        .enumerate()
        .find(|(_, e)| e.name == "fs_rtg")
        .expect("city fragment");
    assert!(
        entry.function.result.is_none(),
        "writer exports an attachment"
    );
    let (h, _) = module
        .global_variables
        .iter()
        .find(|(_, g)| g.name.as_deref() == Some("vt_materials"))
        .expect("VT prefix");
    assert!(
        info.get_entry_point(i)[h].contains(naga::valid::GlobalUse::WRITE),
        "feedback missing"
    );
}

pub(crate) fn check_control(source: &str, probe: bool, feedback: bool) {
    if feedback {
        verify_feedback(source);
    } else if probe {
        verify(source);
    } else {
        verify_original(source);
    }
}

fn verify_original(source: &str) {
    // Prove the only possible writes are the two known increments.
    // The actual pipeline still uses the original, unmodified source.
    verify(&no_feedback(source.to_owned()));
}

// No vertex or fragment stage in the reader may write a shared resource.
pub(crate) fn verify(source: &str) {
    let (module, info) = validated(source);
    let binding = module
        .global_variables
        .iter()
        .find(|(_, v)| v.binding.is_some_and(|b| b.group == 0 && b.binding == 21))
        .expect("missing VT prefix")
        .1;
    assert_eq!(binding.name.as_deref(), Some("vt_materials"));
    assert_eq!(
        binding.space,
        naga::AddressSpace::Storage {
            access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE
        }
    );
    for name in ["vs", "fs_rtg"] {
        let index = module
            .entry_points
            .iter()
            .position(|entry| entry.name == name)
            .expect("VT city entry");
        let ep = info.get_entry_point(index);
        for (handle, var) in module.global_variables.iter() {
            if var.binding.is_some() {
                assert!(
                    !ep[handle]
                        .intersects(naga::valid::GlobalUse::WRITE | naga::valid::GlobalUse::ATOMIC),
                    "unexpected city probe write in {name}: {:?}",
                    var.binding
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vt_control_has_no_storage_writes_in_the_opaque_camera_classes() {
        use crate::{look, pbr_pipeline as p};
        let mask = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX;
        p::with_mask(mask, || {
            let features = look::ShaderFeatures {
                rt_gi: true,
                rt_reflect: true,
                virtual_shadow_maps: true,
                rt_shadows: false,
                ..look::ShaderFeatures::ALL
            };
            look::with_shader_features(features, || {
                for class in [
                    look::CITY_GENERAL,
                    look::CITY_STREET,
                    look::CITY_LANDMARK,
                    look::CITY_SPECIAL,
                    look::CITY_GLASS,
                ] {
                    let src = look::city_shader_source_class(class);
                    let src = crate::rt_composite::ensure_rt_gbuf_wgsl(src, true, true, false);
                    let src = if crate::live_game::owns_camera_faces(class, look::shader_features().park_aaa) {
                        crate::cluster_draw::raster::ownership::class_source(src, class)
                    } else {
                        src
                    };
                    let alt = no_feedback(src);
                    verify(&alt);
                    #[cfg(target_os = "macos")]
                    {
                        let m = naga::front::wgsl::parse_str(&alt).unwrap();
                        let v = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            naga::valid::Capabilities::all(),
                        )
                        .validate(&m)
                        .unwrap();
                        let options = naga::back::msl::Options {
                            lang_version: (2, 4),
                            ..Default::default()
                        };
                        naga::back::msl::write_string(&m, &v, &options, &Default::default())
                            .expect("MSL control");
                    }
                }
            })
        })
    }

    #[test]
    fn inactive_control_keeps_lookup_and_writable_layout_without_feedback() {
        let vt = include_str!("../virtual_texture.wgsl");
        let prefix = vt.split_once("struct VtFilter").unwrap().0;
        let src = format!(
            "const VT_COUNT:u32=24u;
            const VT_SET_COUNT:u32=4u; const CC0_MAT_LAYERS:u32=36u;
            const VT_PAGES:u32=6u; const VT_SIDE:f32=4096.; const VT_TILE:u32=128u;
            const VT_FINE:u32=0u; const VT_TAIL:u32=0u; const VT_LAST:u32=5u;
            const VT_EXTRA_LEVEL:bool=false; const VT_MIP_START:u32=2500u; const VT_RESOLVED:bool=false;
            const VT_GRID:u32=25u; const VT_PITCH:u32=160u; const VT_GUTTER:u32=16u;
            {prefix}
            @vertex fn vs()->@builtin(position) vec4f {{return vec4f(0.);}}
            @fragment fn fs_rtg()->@location(0) vec4f {{
                let v=vt_lookup(32,vec2f(0.5),0u);
                return vec4f(v.uv,v.scale,1.);
            }}"
        );
        verify_original(&src);
        let unexpected = src.replace(
            "let v=vt_lookup",
            "atomicAdd(&vt_materials.counts[0], 1u); let v=vt_lookup",
        );
        assert!(std::panic::catch_unwind(|| verify_original(&unexpected)).is_err());
        let alt = no_feedback(src.clone());
        verify(&alt);
        let access = |source: &str| {
            let module = naga::front::wgsl::parse_str(source).unwrap();
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
            let (h, g) = module
                .global_variables
                .iter()
                .find(|(_, v)| v.binding.is_some_and(|b| b.group == 0 && b.binding == 21))
                .unwrap();
            let fs = module
                .entry_points
                .iter()
                .position(|ep| ep.name == "fs_rtg")
                .unwrap();
            (g.space, info.get_entry_point(fs)[h])
        };
        let (original, used) = access(&src);
        let (same, read) = access(&alt);
        assert_eq!(original, same);
        assert!(used.contains(naga::valid::GlobalUse::WRITE));
        assert!(read.contains(naga::valid::GlobalUse::READ));
        assert!(!read.contains(naga::valid::GlobalUse::WRITE));
    }
}
