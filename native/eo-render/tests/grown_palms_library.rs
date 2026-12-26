//! (`--grown-palms`) The cooked library with the switch on and off, in a process of its own:
//! the switch is the process's.

use std::path::Path;

use eo_render::props_lib::{NONE, PropLibrary};

/// What a model draws, level by level: each corner's place, uv, colour, sway and material.
fn drawn(lib: &PropLibrary, id: usize) -> Vec<Vec<u8>> {
    lib.models[id].meshes.iter().map(|&m| {
        let mut out = Vec::new();
        if m == NONE {
            return out;
        }
        let g = lib.meshes[m as usize];
        for (first, count) in [(g.first, g.count), (g.cut_first, g.cut_count)] {
            for &i in &lib.indices[first as usize..(first + count) as usize] {
                let v = lib.vertices[(g.base_vertex + i as i32) as usize];
                out.extend_from_slice(bytemuck::bytes_of(&v.pos));
                out.extend_from_slice(bytemuck::bytes_of(&v.uv));
                out.extend_from_slice(&v.color);
                out.extend_from_slice(&v.pad.to_le_bytes());
                out.extend_from_slice(bytemuck::bytes_of(&lib.materials[v.material as usize]));
            }
        }
        out
    }).collect()
}

#[test]
fn the_switch_only_appends_the_grown_palms() {
    const CHILD: &str = "EO_TEST_GROWN_PALMS";
    if std::env::var_os(CHILD).is_none() {
        let me = std::thread::current();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .args(["--exact", me.name().unwrap(), "--nocapture"])
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let js = eo_props::JsProps::load().expect("js props");
    let cook = || PropLibrary::cook_full(&repo, &js, 0.30, &Default::default(), [0.0; 4]).expect("cook library");
    let off = cook();
    eo_props::palm_kinds::set_enabled(true);
    let on = cook();
    let table = eo_props::palm_kinds::table();
    let base = eo_render::props_lib2::grown_palm_base(on.models.len()) as usize;
    assert!(base >= off.models.len(), "the grown models come after every other");
    for id in 0..off.models.len() {
        assert!(drawn(&off, id) == drawn(&on, id), "model {id} drawn differently with the switch");
        assert_eq!((off.models[id].lod, off.models[id].cast), (on.models[id].lod, on.models[id].cast), "model {id}");
    }
    assert!(on.models[off.models.len()..base].iter().all(|m| m.meshes == [NONE; 4]));
    assert_eq!(on.models.len() - base, table.models() as usize);
    for id in base..on.models.len() {
        assert!(on.models[id].meshes[..3].iter().all(|&m| m != NONE), "model {id} lacks a level");
    }
    // what they hold (both lists in bytes), and the far meshes' corners (the traced pool's)
    let bytes = |l: &PropLibrary| l.vertices.len() * 32 + l.indices.len() * 4;
    let far: std::collections::HashSet<i64> = (base..on.models.len())
        .flat_map(|id| {
            let g = on.meshes[on.models[id].meshes[2] as usize];
            on.indices[g.first as usize..(g.first + g.count) as usize].iter().map(move |&i| i64::from(g.base_vertex) + i64::from(i))
        })
        .collect();
    eprintln!("grown palms: {} models, {:.1} MB of vertices and indices over {:.1} MB without; far meshes {} vertices", table.models(), (bytes(&on) - bytes(&off)) as f64 / 1e6, bytes(&off) as f64 / 1e6, far.len());
    assert!(bytes(&on) - bytes(&off) < 90_000_000);
}
