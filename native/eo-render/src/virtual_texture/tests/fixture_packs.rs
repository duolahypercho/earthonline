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


// The current city fixtures occupy their own private cache, never the older
// four-pack proof directory or the managed engine's shared cooked cache.
const CITY_MARKER: &[u8] = b"engine10-city-vt";

fn city_fixture() -> Option<(PathBuf, PathBuf)> {
    let Some(cache) = std::env::var_os("EO_LAB_VT_CITY_FIXTURE_CACHE").map(PathBuf::from) else {
        eprintln!("SKIP city fixtures require EO_LAB_VT_CITY_FIXTURE_CACHE");
        return None;
    };
    let cache = cache.canonicalize().expect("private city fixture directory");
    assert_eq!(std::fs::read(cache.join("private-fixture")).unwrap(), CITY_MARKER);
    assert!(std::env::var_os("EO_CC0_ROOT").is_some(), "explicit 4K source root");
    assert!(std::env::var_os("EO_CC0_CACHE").is_none(), "unset shared cooked-cache override");
    for relative in ["cc0", "cc0/vt", "city-receipts"] {
        let dir = cache.join(relative);
        if dir.exists() {
            assert_eq!(dir.canonicalize().unwrap(), dir, "fixture directory is redirected");
        }
    }
    assert_eq!(ac::material_res() as usize, asset::SIDE, "High 4K");
    Some((cache, ac::root().expect("managed 4K source root")))
}

fn scan_defs(city: bool) -> Vec<ac::SetDef> {
    let wanted = if city {
        std::env::var("EO_LAB_VT_CITY_SCAN").ok()
    } else {
        std::env::var("EO_LAB_VT_COMPACT_SCAN").ok()
    };
    let mut defs = if city {
        runtime::CITY_LAYOUT.sources.iter().map(|name| {
            *ac::MATERIAL_SETS.iter().find(|d| d.id == *name).unwrap()
        }).collect::<Vec<_>>()
    } else {
        ac::MATERIAL_SETS.iter().copied()
            .filter(|d| !runtime::CITY_LAYOUT.sources.contains(&d.id)).collect()
    };
    if let Some(wanted) = wanted {
        defs.retain(|d| d.id == wanted);
        assert_eq!(defs.len(), 1, "unknown fixture scan {wanted}");
    }
    defs
}

fn verify_sources(root: &std::path::Path, name: &str) {
    use sha2::{Digest, Sha256};
    let source = ac::Cc0Manifest::get().asset(name).unwrap();
    for f in source.files.iter().filter(|f| f.role != "archive") {
        let bytes = std::fs::read(root.join(&f.path)).unwrap();
        assert_eq!(bytes.len() as u64, f.bytes, "source length {name}:{}", f.role);
        assert_eq!(hex(&Sha256::digest(&bytes)), f.sha256, "source hash {name}:{}", f.role);
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn digest(value: &str) -> asset::Key {
    assert_eq!(value.len(), 64);
    assert!(value.is_ascii());
    let mut key = [0; 32];
    for (i, b) in key.iter_mut().enumerate() {
        *b = u8::from_str_radix(&value[i * 2..i * 2 + 2], 16).unwrap();
    }
    key
}

fn index_pin(path: &std::path::Path) -> asset::Key {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).unwrap();
    // The final 32 bytes of the header authenticate the page directory.
    // Payload length is fixed by the public pack geometry.
    file.seek(SeekFrom::End(-((asset::PAGES * asset::PAGE_BYTES + 32) as i64))).unwrap();
    let mut pin = [0u8; 32];
    file.read_exact(&mut pin).unwrap();
    pin
}

fn receipt_path(cache: &std::path::Path, name: &str) -> PathBuf {
    cache.join("city-receipts").join(format!("{name}.json"))
}

/// Compare each original BC block in every fine and pinned page with the
/// ordinary High 4K cook, including wrapping into its 16-texel gutters.
fn compare_pages(pack: &asset::Pack, cooked: &ac::CookedSet) {
    assert_eq!(cooked.res as usize, asset::SIDE);
    assert_eq!(cooked.kind, ac::SetKind::Material);
    assert_eq!(pack.means, [
        cooked.mean_rgb[0], cooked.mean_rgb[1], cooked.mean_rgb[2],
        cooked.mean_rough, cooked.mean_ao, cooked.mean_height,
        cooked.size_m[0], cooked.size_m[1],
    ]);
    assert_eq!(pack.tail.len(), asset::PINNED);
    let blocks = asset::PITCH / 4;
    let tile = asset::TILE / 4;
    let border = asset::BORDER / 4;
    let mut checked = 0;
    for mip in 0..asset::LEVELS {
        let side = (asset::SIDE >> mip) / 4;
        let grid = (side / tile).max(1);
        for map in &cooked.maps {
            assert_eq!(map[mip].len(), side * side * 16);
        }
        for y in 0..grid {
            for x in 0..grid {
                let id = asset::page_id(mip, x, y).unwrap();
                let bytes = pack.read(id).expect("authenticated page");
                assert_eq!(bytes.len(), asset::PAGE_BYTES);
                if id >= asset::FINE {
                    assert_eq!(bytes, pack.tail[id - asset::FINE]);
                }
                for (i, block) in bytes.chunks_exact(16).enumerate() {
                    let map = i / (blocks * blocks);
                    let at = i % (blocks * blocks);
                    let px = (x * tile + at % blocks + 4 * side - border) % side;
                    let py = (y * tile + at / blocks + 4 * side - border) % side;
                    let source = (py * side + px) * 16;
                    assert_eq!(block, &cooked.maps[map][mip][source..source + 16],
                        "{} mip {mip} cell ({x},{y}) map {map} block {at}", cooked.id);
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, asset::PAGES);
}

fn current_city_pack(cache: &std::path::Path, root: &std::path::Path, def: &ac::SetDef) -> asset::Pack {
    let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(receipt_path(cache, def.id)).unwrap()).unwrap();
    assert_eq!(receipt["scan"], def.id);
    assert_eq!(receipt["checked_pages"], asset::PAGES);
    let key = receipt["key"].as_str().expect("pack key");
    let pin = receipt["index_sha256"].as_str().expect("index digest");
    let path = cache.join("cc0/vt").join(format!("{key}.eovt"));
    // First require the exact private receipt and complete pinned chain.
    let pinned = asset::Pack::open_verified(&path, digest(key), digest(pin)).unwrap();
    // The regular loader computes the *compiled* cook key. A stale receipt
    // can never count as an exact warm hit, even if the old pack opens.
    let current = asset::load_scan(root, def, Some(cache), false).unwrap();
    assert!(current.cached && current.pageable() && !current.fallback, "{} is not a real warm hit", def.id);
    assert_eq!(current.key, pinned.key, "stale High fixture for {}", def.id);
    assert_eq!(current.tail, pinned.tail);
    pinned
}

fn verify_missing_source(cache: &std::path::Path, def: &ac::SetDef, real: &asset::Pack) {
    let absent_source = cache.join("absent-source-probe");
    let absent_cache = cache.join("absent-cache-probe");
    assert!(!absent_source.exists() && !absent_cache.exists());
    let from_cache = asset::load_city_scan(&absent_source, def, Some(cache), false).unwrap();
    assert!(from_cache.cached && from_cache.pageable() && !from_cache.fallback);
    assert_eq!(from_cache.key, real.key);
    assert_eq!(from_cache.tail, real.tail);
    // Same real loader error and fallback constructor used by cc0_runtime.
    assert!(asset::load_city_scan(&absent_source, def, Some(&absent_cache), false).is_err());
    assert!(!absent_cache.exists());
    let neutral = asset::unavailable_scan(def);
    assert!(neutral.fallback && !neutral.pageable());
    assert_ne!(neutral.key, real.key);
    assert_eq!(neutral.tail.len(), asset::PINNED);
    assert!(neutral.tail.iter().all(|tile| tile.len() == asset::PAGE_BYTES));
    assert!(neutral.tail.windows(2).all(|pair| pair[0] == pair[1]));
    assert!(neutral.read(0).is_err());
}

#[test]
fn prepare_city_verified_packs() {
    if std::env::var("EO_LAB_PREPARE_CITY_VT").as_deref() != Ok("1") {
        eprintln!("SKIP private city VT cook disabled");
        return;
    }
    let (cache, root) = city_fixture().expect("private marked city fixture");
    let previous = ac::rough_mips();
    ac::set_rough_mips(true);
    std::fs::create_dir_all(cache.join("city-receipts")).unwrap();
    for def in scan_defs(true) {
        verify_sources(&root, def.id);
        let first = asset::load_scan(&root, &def, Some(&cache), false).unwrap();
        assert!(first.pageable() && !first.fallback);
        let key = hex(&first.key);
        let path = cache.join("cc0/vt").join(format!("{key}.eovt"));
        let pin = index_pin(&path);
        let verified = asset::Pack::open_verified(&path, first.key, pin).unwrap();
        let cooked = ac::load_cached(&root, &def, Some(&cache)).unwrap();
        compare_pages(&verified, &cooked);
        verify_missing_source(&cache, &def, &verified);
        let receipt = serde_json::json!({
            "scan": def.id, "key": key, "index_sha256": hex(&pin), "checked_pages": asset::PAGES,
        });
        let dest = receipt_path(&cache, def.id);
        let staging = dest.with_extension("tmp");
        std::fs::write(&staging, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        std::fs::rename(staging, dest).unwrap();
        let warm = current_city_pack(&cache, &root, &def);
        assert_eq!(warm.key, first.key);
        eprintln!("VT city verified {} key={} index={} pages={} first_cached={}",
            def.id, key, hex(&pin), asset::PAGES, first.cached);
    }
    ac::set_rough_mips(previous);
}

#[test]
fn verify_city_real_scans() {
    let Some((cache, root)) = city_fixture() else { return; };
    let previous = ac::rough_mips();
    ac::set_rough_mips(true);
    for def in scan_defs(true) {
        verify_sources(&root, def.id);
        let pack = current_city_pack(&cache, &root, &def);
        let cooked = ac::load_cached(&root, &def, Some(&cache)).unwrap();
        assert!(cooked.from_cache, "verification requires the prepared ordinary cook");
        compare_pages(&pack, &cooked);
        verify_missing_source(&cache, &def, &pack);
        eprintln!("VT city warm {} key={} pinned={} fine={}", def.id, hex(&pack.key), asset::PINNED, asset::FINE);
    }
    ac::set_rough_mips(previous);
}

#[test]
fn verify_city_compact_scans() {
    let Some((cache, root)) = city_fixture() else { return; };
    let previous = ac::rough_mips();
    ac::set_rough_mips(true);
    let def = scan_defs(false);
    assert_eq!(runtime::CITY_LAYOUT.sets() + 9, ac::MATERIAL_SETS.len());
    let mask = crate::pbr_pipeline::BIT_VIRTUAL_TEXTURES | crate::pbr_pipeline::BIT_VT_CITY;
    crate::pbr_pipeline::with_mask(mask, || {
        for def in def {
            verify_sources(&root, def.id);
            let layer = cc0::layer_of(def.id).unwrap();
            assert!(runtime::index(layer).is_none());
            assert!((layer as usize) < cc0::material_layers() - runtime::CITY_LAYOUT.sets());
            let cooked = ac::load_cached(&root, &def, Some(&cache)).unwrap();
            assert_eq!(cooked.kind, ac::SetKind::Material);
            assert_eq!(cooked.res as usize, asset::SIDE);
            for map in &cooked.maps {
                assert_eq!(map.len(), asset::LEVELS);
                for (mip, bytes) in map.iter().enumerate() {
                    assert_eq!(bytes.len(), (asset::SIDE >> mip).pow(2));
                }
            }
            eprintln!("VT compact ordinary {} layer={layer} 4K maps cached={}", def.id, cooked.from_cache);
        }
    });
    ac::set_rough_mips(previous);
}

/// All 27 exact measured keys in registration order, independently verified
/// against the compiled recipe. Keep resolved source receipts separate from
/// the managed-launch identities supplied by the caller.
pub(super) fn city_packs() -> Option<Vec<asset::Pack>> {
    let (cache, root) = city_fixture()?;
    assert!(std::env::var_os("EO_LAB_VT_CITY_SCAN").is_none(), "GPU fixture requires all scans");
    let expected = std::env::var("EO_LAB_VT_CITY_KEYS").expect("expected 27 managed pack keys");
    let keys = expected.split(',').collect::<Vec<_>>();
    assert_eq!(keys.len(), runtime::CITY_LAYOUT.sets());
    assert!(ac::rough_mips());
    Some(scan_defs(true).iter().zip(keys).map(|(def, key)| {
        let pack = current_city_pack(&cache, &root, def);
        assert_eq!(hex(&pack.key), key, "different managed High key for {}", def.id);
        pack
    }).collect())
}


/// Each chart column has an independently chosen source and mip-zero cell.
pub(super) fn city_set(column: usize) -> usize {
    (column * 7 + 3) % runtime::CITY_LAYOUT.sets()
}

pub(super) fn city_cell(column: usize) -> (usize, usize) {
    let grid = asset::SIDE / asset::TILE;
    ((column * 13 + 5) % grid, (column * 7 + 11) % grid)
}

pub(super) fn city_fine_page(column: usize) -> usize {
    let (x, y) = city_cell(column);
    asset::page_id(0, x, y).unwrap()
}

pub(super) struct CityAtlas {
    pub views: [wgpu::TextureView; 3],
    pub sampler: wgpu::Sampler,
    pub table: Vec<u32>,
    textures: [wgpu::Texture; 3],
    base: u32,
}

impl CityAtlas {
    /// Add one authentic fine page per source, distributed through all
    /// three physical atlas slices, retaining the existing pinned chain.
    pub fn add_fine(&mut self, queue: &wgpu::Queue, packs: &[asset::Pack]) {
        let layout = runtime::CITY_LAYOUT;
        for column in 0..layout.sets() {
            let set = city_set(column);
            let page = city_fine_page(column);
            let slot = layout.locked() + column * (layout.slots() - layout.locked() - 1) / (layout.sets() - 1);
            let bytes = packs[set].read(page).expect("authenticated real fine page");
            runtime::upload(queue, &self.textures, self.base, slot, &bytes);
            self.table[set * asset::PAGES + page] = (slot + 1) as u32;
        }
        assert_eq!(self.table.iter().filter(|&&n| n != 0).count(),
            layout.locked() + layout.sets());
    }
}

/// Keep the normal production array layer offset and allocate only its
/// physical base level. Only the three shared atlas slices receive uploads.
pub(super) fn city_atlas(
    device: &wgpu::Device, queue: &wgpu::Queue, packs: &[asset::Pack], base: u32,
) -> CityAtlas {
    let layout = runtime::CITY_LAYOUT;
    assert_eq!(packs.len(), layout.sets());
    let physical_layers = base.checked_add(layout.slices as u32).unwrap();
    assert!(physical_layers <= device.limits().max_texture_array_layers);
    let bytes = 3 * asset::SIDE.pow(2) as u64 * u64::from(physical_layers);
    eprintln!("VT city fixture physical layers={physical_layers} base={base} atlas={} MiB, ordinary offsets unpopulated",
        bytes / (1024 * 1024));
    let textures = cc0::FORMATS.map(|format| device.create_texture(&wgpu::TextureDescriptor {
        label: Some("VT city real source atlas"),
        size: wgpu::Extent3d {
            width: asset::SIDE as u32, height: asset::SIDE as u32,
            depth_or_array_layers: physical_layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }));
    let views = textures.each_ref().map(|texture| texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    }));
    let mut table = vec![0; layout.count()];
    for (set, pack) in packs.iter().enumerate() {
        assert!(pack.pageable() && !pack.fallback);
        assert_eq!(pack.tail.len(), asset::PINNED);
        for (tail, bytes) in pack.tail.iter().enumerate() {
            let slot = set * asset::PINNED + tail;
            let id = set * asset::PAGES + asset::FINE + tail;
            assert_eq!(bytes.len(), asset::PAGE_BYTES);
            runtime::upload(queue, &textures, base, slot, bytes);
            table[id] = (slot + 1) as u32;
        }
    }
    assert_eq!(table.iter().filter(|&&n| n != 0).count(), layout.locked());
    CityAtlas { views, sampler: cc0::Cc0Gpu::new(device).sampler, table, textures, base }
}

/// Ordinary compressed source texels, with no virtual lookup. The first 27
/// layers hold the full 128..4 px ordinary mip tails. The next 27 hold raw
/// 128 px fine interiors extracted directly from the ordinary 4K BC mip.
/// Only the small representative source regions enter the reference device.
pub(super) fn city_reference(
    device: &wgpu::Device, queue: &wgpu::Queue,
) -> ([wgpu::TextureView; 3], wgpu::Sampler) {
    let (cache, root) = city_fixture().expect("prepared city sources");
    assert!(ac::rough_mips());
    let sets = runtime::CITY_LAYOUT.sets();
    let textures = cc0::FORMATS.map(|format| device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ordinary BC representative city source maps"),
        size: wgpu::Extent3d {
            width: asset::TILE as u32, height: asset::TILE as u32,
            depth_or_array_layers: (sets * 2) as u32,
        },
        mip_level_count: asset::PINNED as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }));
    let write = |tex: &wgpu::Texture, layer: usize, mip: usize, side: usize, bytes: &[u8]| {
        assert_eq!(bytes.len(), side * side);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex, mip_level: mip as u32,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some((side * 4) as u32), rows_per_image: None,
            },
            wgpu::Extent3d { width: side as u32, height: side as u32, depth_or_array_layers: 1 },
        );
    };
    for column in 0..sets {
        let set = city_set(column);
        let def = ac::MATERIAL_SETS.iter().find(|d| d.id == runtime::CITY_LAYOUT.sources[set]).unwrap();
        let cooked = ac::load_cached(&root, def, Some(&cache)).unwrap();
        assert!(cooked.from_cache && cooked.res as usize == asset::SIDE && cooked.kind == ac::SetKind::Material);
        let (x, y) = city_cell(column);
        let blocks = asset::TILE / 4;
        let src_blocks = asset::SIDE / 4;
        for (tex, map) in textures.iter().zip(&cooked.maps) {
            for mip in asset::TAIL..asset::LEVELS {
                write(tex, set, mip - asset::TAIL, asset::SIDE >> mip, &map[mip]);
            }
            let mut interior = Vec::with_capacity(asset::TILE.pow(2));
            for row in 0..blocks {
                let start = ((y * blocks + row) * src_blocks + x * blocks) * 16;
                interior.extend_from_slice(&map[0][start..start + blocks * 16]);
            }
            write(tex, sets + set, 0, asset::TILE, &interior);
        }
    }
    let views = textures.each_ref().map(|texture| texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    }));
    (views, cc0::Cc0Gpu::new(device).sampler)
}
