use std::collections::{BTreeSet, HashSet};

use eo_agents::library::Library;
use eo_agents::{AgentMaterial, AgentVertex, F_GLASS, GpuMesh, M_ATLAS, M_CONTACT, M_HEAD, M_PAINT};
use wgpu::naga;

use super::*;
use crate::look::{ShaderFeatures, with_shader_features};

/// The functions `entry` can call, by their calls in the text (a call behind a constant
/// false still counts: what is missing here is missing from the compiled text).
pub(in crate::agents) fn reached(src: &str, entry: &str) -> BTreeSet<String> {
    fn calls(block: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
        for s in block {
            match s {
                naga::Statement::Call { function, .. } => out.push(*function),
                naga::Statement::Block(b) => calls(b, out),
                naga::Statement::If { accept, reject, .. } => {
                    calls(accept, out);
                    calls(reject, out);
                }
                naga::Statement::Switch { cases, .. } => cases.iter().for_each(|c| calls(&c.body, out)),
                naga::Statement::Loop { body, continuing, .. } => {
                    calls(body, out);
                    calls(continuing, out);
                }
                _ => {}
            }
        }
    }
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let entry = m.entry_points.iter().find(|e| e.name == entry).expect("the entry point");
    let mut todo = Vec::new();
    calls(&entry.function.body, &mut todo);
    let mut seen = HashSet::new();
    let mut names = BTreeSet::new();
    while let Some(h) = todo.pop() {
        if seen.insert(h) {
            names.extend(m.functions[h].name.clone());
            calls(&m.functions[h].body, &mut todo);
        }
    }
    names
}

fn library(materials: &[AgentMaterial]) -> Library {
    let mut lib = Library::default();
    lib.materials.extend_from_slice(materials);
    for (i, _) in materials.iter().enumerate() {
        for k in 0..3u32 {
            lib.vertices.push(AgentVertex { tag: eo_agents::tag_with_role(i as u32, 0, 0), ..Default::default() });
            lib.indices.push(i as u32 * 3 + k);
        }
        lib.meshes.push(GpuMesh { first_index: i as u32 * 3, index_count: 3, ..Default::default() });
    }
    lib
}

#[test]
fn agent_shaders_by_kind_facts_come_from_the_drawn_materials() {
    let person = AgentMaterial { flags: M_ATLAS, base: [1.; 4], ..Default::default() };
    let car = AgentMaterial { flags: M_PAINT | M_HEAD | F_GLASS, ..Default::default() };
    let odd = AgentMaterial {
        flags: M_CONTACT, emissive: [0., 0., 0., -3.], thin_absorption: -258., ..Default::default()
    };
    let lib = library(&[person, car, odd]);
    let f = facts(&lib, [0].into_iter()).unwrap();
    assert!(!f.kinds.has(Kinds::PAINT | Kinds::LAMP | Kinds::GLASS | Kinds::THIN | Kinds::BLEND));
    assert!(!f.contact && !f.pbr && !f.brushed);
    let f = range_facts(&lib, &[0..2]).unwrap();
    assert!(f.kinds.has(Kinds::PAINT) && f.kinds.has(Kinds::LAMP) && f.kinds.has(Kinds::GLASS) && !f.contact);
    let f = facts(&lib, 0..3).unwrap();
    assert!(f.contact && f.pbr && f.brushed);
    // out of range: nothing proven
    assert!(facts(&lib, 0..4).is_none());
    let mut bad = library(&[person]);
    bad.indices[0] = 99;
    assert!(facts(&bad, 0..1).is_none());
}

#[test]
fn agent_shaders_by_kind_needs_the_switch() {
    let [on, off] = SWITCHES;
    assert!(accepts(on) && accepts(off) && !accepts("--agent-shaders"));
    assert!(with_setting(true, || requested()));
    assert!(with_setting(false, || !requested()));
}

#[test]
fn agent_shaders_by_kind_car_receiver_validates_without_the_peoples_code() {
    let f = ShaderFeatures {
        car_materials: true, car_finish: true, physical_materials: true, rt_gi: true, rt_reflect: true,
        rt_shadows: true, restir_di: true, pt_restir_di: false, path_trace: false, pt_specular: false,
        interior_volumes: false, supermarket: false, interior_pbr: false,
        ..ShaderFeatures::ALL
    };
    let drawn = Kinds::of(&AgentMaterial { flags: M_PAINT | M_HEAD, ..Default::default() });
    let facts = Facts { kinds: drawn, contact: false, pbr: false, brushed: false };
    with_shader_features(f, || {
        let module = crate::agents::physical_materials_test_source()
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
        let whole = crate::agents::opaque_receiver_source(&module, "AgOut", "ag_shade(in)");
        let by = cars(&whole, facts).expect("a car receiver by kind");
        crate::cache_visibility_test::validate(&by);
        crate::agents::depth_first::check(&by);
        let (before, after) = (reached(&whole, "fs_rtg"), reached(&by, "fs_rtg"));
        for gone in ["ag_contact", "pp_person", "pl_person", "pb_person", "ag_rail_rider"] {
            assert!(!after.contains(gone), "{gone}");
        }
        assert!(before.contains("pp_person"));
        // the cars' own stays
        for kept in ["ag_car_prepare", "ag_car_finish", "look_light"] {
            assert!(after.contains(kept), "{kept}");
        }
        // applied twice (as with `--car-split` before it) it still validates
        let (split, _) = car_split::specialise(&module, drawn).unwrap();
        let split = crate::agents::opaque_receiver_source(&split, "AgOut", "ag_shade(in)");
        crate::cache_visibility_test::validate(&cars(&split, facts).unwrap());
        // not the cars' module: nothing
        assert!(cars(&whole.replacen("const AG_PIPE: u32 = 1u;", "const AG_PIPE: u32 = 0u;", 1), facts).is_none());
    });
}
