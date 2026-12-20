use crate::{cc0, virtual_texture as runtime};
use eo_assets::{cc0 as ac, virtual_texture as asset};
use std::path::PathBuf;

/// Run explicitly before the device-only case. Only a marked scratch cache
/// can be populated. The second load must hit each exact measured key.
#[test]
fn prepare_verified_packs() {
    use sha2::{Digest, Sha256};
    if std::env::var("EO_LAB_PREPARE_VT").as_deref() != Ok("1") {
        eprintln!("SKIP private VT cook disabled");
        return;
    }
    let cache = PathBuf::from(std::env::var_os("EO_LAB_VT_FIXTURE_CACHE").expect("private cache"));
    assert_eq!(
        std::fs::read(cache.join("private-fixture")).unwrap(),
        b"engine10"
    );
    assert!(std::env::var_os("EO_CC0_ROOT").is_some());
    let root = ac::root().expect("managed 4K source root");
    let expected = std::env::var("EO_LAB_VT_KEYS").unwrap();
    let keys = expected.split(',').collect::<Vec<_>>();
    assert_eq!(keys.len(), runtime::SETS);
    let previous = ac::rough_mips();
    ac::set_rough_mips(true);
    for (i, name) in runtime::PILOT.iter().enumerate() {
        let source = ac::Cc0Manifest::get().asset(name).unwrap();
        for file in source.files.iter().filter(|f| f.role != "archive") {
            let bytes = std::fs::read(root.join(&file.path)).unwrap();
            assert_eq!(bytes.len() as u64, file.bytes);
            assert_eq!(
                Sha256::digest(&bytes)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
                file.sha256
            );
        }
        let def = ac::MATERIAL_SETS.iter().find(|d| d.id == *name).unwrap();
        let pack = asset::load_scan(&root, def, Some(&cache), false).unwrap();
        let key = pack
            .key
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        assert_eq!(key, keys[i], "different High play cook for {name}");
        assert!(pack.pageable());
        eprintln!("verified {name} cached={} key={key}", pack.cached);
    }
    let loaded = packs().expect("private cache");
    ac::set_rough_mips(previous);
    assert_eq!(loaded.len(), runtime::SETS);
}

/// An explicit private cache holds the four exact packs from the managed
/// launch. The normal loader verifies the content key, index and pinned pages.
pub(super) fn packs() -> Option<Vec<asset::Pack>> {
    let Some(cache) = std::env::var_os("EO_LAB_VT_FIXTURE_CACHE").map(PathBuf::from) else {
        eprintln!("SKIP EO_LAB_VT_FIXTURE_CACHE not set (private copy of four real VT packs)");
        return None;
    };
    assert!(
        std::env::var_os("EO_CC0_ROOT").is_some(),
        "set EO_CC0_ROOT to the managed CC0 inputs"
    );
    let root = ac::root().expect("EO_CC0_ROOT fixture inputs unavailable");
    assert_eq!(
        ac::material_res() as usize,
        asset::SIDE,
        "fixture requires 4K CC0"
    );
    assert!(ac::rough_mips(), "fixture requires play rough mips");
    let directory = cache.join("cc0/vt");
    let files =
        std::fs::read_dir(&directory).expect("private fixture cc0/vt directory unavailable");
    let pack_count = files
        .map(|entry| entry.expect("reading fixture pack directory").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "eovt"))
        .count();
    assert_eq!(
        pack_count,
        runtime::SETS,
        "private fixture must contain exactly the four launch packs"
    );
    let expected =
        std::env::var("EO_LAB_VT_KEYS").expect("expected managed pack keys in pilot order");
    let keys = expected.split(',').collect::<Vec<_>>();
    assert_eq!(keys.len(), runtime::SETS);
    let packs = runtime::PILOT
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let def = ac::MATERIAL_SETS
                .iter()
                .find(|set| set.id == *name)
                .expect("registered VT pilot");
            assert!(directory.join(format!("{}.eovt", keys[i])).is_file());
            let pack = asset::load_scan(&root, def, Some(&cache), false)
                .unwrap_or_else(|err| panic!("fixture pack {name}: {err}"));
            // A missing/corrupt exact pack can trigger the normal loader's private
            // cache rebuild. Never let that result count as the launch pack.
            assert!(
                pack.cached && pack.pageable(),
                "fixture pack {name} was not a verified cache hit"
            );
            assert_eq!(pack.tail.len(), asset::PINNED);
            let hex = pack
                .key
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            assert_eq!(hex, keys[i], "pack differs from measured scene");
            for page in 0..asset::PAGES {
                assert_eq!(
                    pack.read(page).expect("page checksum").len(),
                    asset::PAGE_BYTES
                );
            }
            eprintln!(
                "VT fixture {name} key={hex} verified_pages={}",
                asset::PAGES
            );
            pack
        })
        .collect();
    Some(packs)
}

pub(super) struct Atlas {
    pub views: [wgpu::TextureView; 3],
    pub sampler: wgpu::Sampler,
    pub table: Vec<u32>,
}

/// Same physical atlas as the runtime, with logical layers 0..SETS and
/// VT_BASE=0 for this fixture. Fine slots use mip-zero keys in row-major order,
/// interleaved by pilot: fine index i => set i%SETS, page i/SETS.
/// Pinned tails occupy slots [0, LOCKED); fine pages start at LOCKED.
pub(super) fn atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    packs: &mut [asset::Pack],
    fine_slots: usize,
) -> Atlas {
    assert_eq!(packs.len(), runtime::SETS);
    assert!(fine_slots <= runtime::SLOTS - runtime::LOCKED);
    assert!(
        fine_slots == 0 || fine_slots >= runtime::SETS,
        "partial fixture must cover all four pilots"
    );
    let textures = cc0::FORMATS.map(|format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("VT fixture physical atlas"),
            size: wgpu::Extent3d {
                width: asset::SIDE as u32,
                height: asset::SIDE as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: asset::LEVELS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    });
    let views = textures.each_ref().map(|texture| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
    });
    let sampler = cc0::Cc0Gpu::new(device).sampler;
    let mut table = vec![0; runtime::COUNT];

    for (set, pack) in packs.iter().enumerate() {
        assert_eq!(pack.tail.len(), asset::PINNED);
        for (tail, bytes) in pack.tail.iter().enumerate() {
            let page = asset::FINE + tail;
            let slot = set * asset::PINNED + tail;
            assert_eq!(bytes.len(), asset::PAGE_BYTES);
            runtime::upload(queue, &textures, 0, slot, bytes);
            table[set * asset::PAGES + page] = (slot + 1) as u32;
        }
    }
    let grid = asset::SIDE / asset::TILE;
    for i in 0..fine_slots {
        let set = i % runtime::SETS;
        let page = i / runtime::SETS;
        assert_eq!(asset::page_id(0, page % grid, page / grid), Some(page));
        let bytes = packs[set].read(page).expect("verified real fine VT page");
        assert_eq!(bytes.len(), asset::PAGE_BYTES);
        let slot = runtime::LOCKED + i;
        runtime::upload(queue, &textures, 0, slot, &bytes);
        table[set * asset::PAGES + page] = (slot + 1) as u32;
    }
    assert_eq!(
        table.iter().filter(|&&entry| entry != 0).count(),
        runtime::LOCKED + fine_slots
    );
    Atlas {
        views,
        sampler,
        table,
    }
}
