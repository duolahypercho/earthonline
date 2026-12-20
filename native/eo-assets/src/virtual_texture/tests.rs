use super::*;

#[test]
fn page_ids_are_dense_and_identity_tracks_recipe_and_roles() {
    let mut next = 0;
    for m in 0..LEVELS {
        let n = ((SIDE >> m) / TILE).max(1);
        for y in 0..n {
            for x in 0..n {
                assert_eq!(page_id(m, x, y), Some(next));
                next += 1;
            }
        }
        assert_eq!(page_id(m, n, 0), None);
    }
    assert_eq!(page_id(LEVELS, 0, 0), None);
    assert_eq!(next, PAGES);
    let key = content_key(b"rough", &[("normal", [42; 32])]);
    assert_ne!(key, content_key(b"plain", &[("normal", [42; 32])]));
    assert_ne!(key, content_key(b"rough", &[("albedo", [42; 32])]));
    assert_ne!(key, content_key(b"rough", &[("normal", [41; 32])]));
}

fn check_page(set: &CookedSet, data: &[u8], mip: usize, x: usize, y: usize) {
    let n = (SIDE >> mip) / 4;
    for map in 0..3 {
        for by in 0..PITCH / 4 {
            for bx in 0..PITCH / 4 {
                let sx = (x * TILE / 4 + bx + 4 * n - BORDER / 4) % n;
                let sy = (y * TILE / 4 + by + 4 * n - BORDER / 4) % n;
                let dst = map * PITCH * PITCH + (by * (PITCH / 4) + bx) * 16;
                let src = (sy * n + sx) * 16;
                assert_eq!(&data[dst..dst + 16], &set.maps[map][mip][src..src + 16]);
            }
        }
    }
}

#[test]
fn repeat_edges_all_channels_pinned_mips_and_corruption() -> Result<()> {
    let key = [43; 32];
    let set = CookedSet {
        id: "test".into(),
        kind: SetKind::Material,
        res: SIDE as u32,
        maps: std::array::from_fn(|k| {
            (0..LEVELS)
                .map(|m| {
                    (0..(SIDE >> m).pow(2))
                        .map(|i| ((i / 16 + i / 8192 + k * 23 + m * 7) % 251) as u8)
                        .collect()
                })
                .collect()
        }),
        mean_rgb: [0.5; 3],
        mean_rough: 0.7,
        mean_ao: 1.,
        mean_height: 0.3,
        size_m: [2., 1.],
        from_cache: false,
        ms: 0.,
    };
    let path = std::env::temp_dir().join(format!("vt-{}-test.eovt", std::process::id()));
    let mut file = File::create(&path)?;
    let pin = cook(&mut file, key, &set)?;
    assert!(Pack::open_verified(&path, [0; 32], pin).is_err());
    assert!(Pack::open_verified(&path, key, [0; 32]).is_err());
    let pack = Pack::open_verified(&path, key, pin)?;
    for (m, x, y) in [(0, 0, 0), (0, 31, 31), (1, 10, 6), (4, 1, 0)] {
        check_page(&set, &pack.read(page_id(m, x, y).unwrap())?, m, x, y);
    }
    for m in TAIL..LEVELS {
        check_page(&set, &pack.tail[m - TAIL], m, 0, 0);
    }
    assert!(pack.read(PAGES).is_err());
    file.seek(SeekFrom::Start(HEADER as u64))?;
    file.write_all(&[255])?;
    assert!(pack.read(0).is_err());
    assert!(pack.read(1).is_ok());
    file.seek(SeekFrom::End(-1))?;
    file.write_all(&[255])?;
    assert!(Pack::open_verified(&path, key, pin).is_err());
    file.set_len(256)?;
    assert!(Pack::open_verified(&path, key, pin).is_err());
    drop(file);
    fs::remove_file(&path)?;
    assert!(pack.read(0).is_err());
    Ok(())
}

#[test]
fn installed_scans_match_the_existing_bc_mip_chains() -> Result<()> {
    let Some(root) = cc0::root().filter(|path| cc0::available(path).is_ok()) else {
        eprintln!("optional CC0 set absent");
        return Ok(());
    };
    let Some(dir) = std::env::var_os("EO_VT_TEST_CACHE").map(PathBuf::from) else {
        eprintln!("set EO_VT_TEST_CACHE to exercise installed 4K scans");
        return Ok(());
    };
    for name in [
        "WoodSiding009",
        "WoodSiding011",
        "brick_wall_006",
        "yellow_bricks",
    ] {
        let def = cc0::MATERIAL_SETS.iter().find(|d| d.id == name).unwrap();
        let set = cc0::load_cached(&root, def, Some(&dir))?;
        let cold = load_scan(&root, def, Some(&dir), true)?;
        let warm = load_scan(&root, def, Some(&dir), false)?;
        assert!(!cold.cached && warm.cached && warm.pageable());
        assert_eq!(warm.means[6..], set.size_m);
        let start = Instant::now();
        for m in 0..LEVELS {
            let grid = ((SIDE >> m) / TILE).max(1);
            for y in 0..grid {
                for x in 0..grid {
                    check_page(&set, &warm.read(page_id(m, x, y).unwrap())?, m, x, y);
                }
            }
        }
        eprintln!(
            "{name} BC {} B, key {:02x?}, pack {} B, tile {:.2} ms, warm {:.2} ms, {} page reads with block comparisons {:.2} ms",
            set.bytes(),
            warm.key,
            HEADER + PAGES * PAGE_BYTES,
            cold.ms,
            warm.ms,
            PAGES,
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok(())
}


#[test]
fn city_virtual_missing_source_has_own_identity_and_neutral_chain() {
    let def = cc0::MATERIAL_SETS.iter().find(|s| s.id == "worn_asphalt").unwrap();
    let fallback = unavailable_scan(def);
    assert!(fallback.fallback);
    assert!(!fallback.pageable());
    assert_ne!(fallback.key, scan_key(def).unwrap());
    assert_eq!(fallback.tail.len(), PINNED);
    assert!(fallback.tail.iter().all(|bytes| bytes.len() == PAGE_BYTES));
    let detail = unavailable_detail(1);
    assert_eq!(detail.kind, SetKind::Decal);
    for map in detail.maps {
        assert_eq!(map.len(), cc0::mip_count(cc0::DECAL_RES) as usize);
        for (mip, bytes) in map.iter().enumerate() {
            assert_eq!(bytes.len(), ((cc0::DECAL_RES >> mip) as usize).pow(2));
        }
    }
}
