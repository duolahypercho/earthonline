#![cfg(feature = "tool")]

use eo_hot::guard::{host_reasons, reasons};

#[test]
fn only_separately_loaded_sources_can_change_layout() {
    let root = std::env::temp_dir().join(format!("eo-resident-guard-{}", std::process::id()));
    let before = root.join("old");
    let after = root.join("new");
    let module = "eo-app/src/play/resident";
    for path in [&before, &after] {
        std::fs::create_dir_all(path.join(module)).unwrap();
        std::fs::create_dir_all(path.join("eo-player/src/momentum")).unwrap();
        std::fs::create_dir_all(path.join("eo-render/src/view_detail")).unwrap();
    }
    let change = |file: &str| {
        std::fs::write(before.join(file), "struct State(u32);").unwrap();
        std::fs::write(after.join(file), "struct State(Box<u64>);").unwrap();
    };
    for name in ["camera", "gameplay", "kernel", "world"] {
        change(&format!("{module}/{name}.rs"));
    }
    change("eo-render/src/view_detail/predict.rs");
    change("eo-player/src/momentum/physics.rs");
    assert_eq!(reasons(&before, &after).unwrap().len(), 6);
    assert!(host_reasons(&before, &after, true).unwrap().is_empty());

    // A simultaneous host edit must still block the ordinary branch patch.
    for name in ["mod", "abi", "loader", "host", "world_abi"] {
        change(&format!("{module}/{name}.rs"));
    }
    let guarded = [
        "eo-player/src/gameplay.rs",
        "eo-player/src/momentum/abi.rs",
        "eo-render/src/view_detail/abi.rs",
        "eo-render/src/view_detail.rs",
        "eo-player/src/momentum.rs",
    ];
    for name in guarded {
        change(name);
    }
    let why = host_reasons(&before, &after, true).unwrap();
    for name in guarded.into_iter().chain(["mod.rs", "resident/abi.rs", "loader.rs", "host.rs", "world_abi.rs"]) {
        assert!(why.iter().any(|reason| reason.contains(name)), "{why:?}");
    }
    std::fs::remove_dir_all(root).unwrap();
}
