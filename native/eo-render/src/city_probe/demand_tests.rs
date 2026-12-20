use super::*;
fn put(bytes: &mut [u8], i: usize, v: u32) {
    bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}
fn fixture() -> Vec<u8> {
    let mut bytes = vec![0; BYTES as usize];
    for scan in 0..SETS {
        for mip in vt::TAIL..vt::LEVELS {
            let id = scan * vt::PAGES + vt::page_id(mip, 0, 0).unwrap();
            put(
                &mut bytes[P..],
                id,
                (1 + scan * vt::PINNED + mip - vt::TAIL) as u32,
            );
        }
    }
    bytes
}

#[test]
fn active_rows_cover_mixed_materials_prior_counts_and_coarse_fallback() {
    let mut start = fixture();
    let a = vt::page_id(0, 3, 2).unwrap();
    let b = 3 * vt::PAGES + vt::page_id(2, 1, 1).unwrap();
    put(&mut start[P..], a, (LOCKED + 1) as u32);
    put(&mut start, b, 5);
    put(&mut start, N, 5);
    let mut real = start.clone();
    put(&mut real, a, 7);
    put(&mut real, b, 8);
    put(&mut real, N, 8);
    let data = report(&start, &real, &real).unwrap();
    assert_eq!(data["equal"], true);
    assert_eq!(data["samples"], json!([10, 10]));
    assert_eq!(data["missing"], json!([3, 3]));
    let rows = data["rows"].as_array().unwrap();
    assert!(rows.contains(&json!([a, LOCKED + 1, 0, 7, 7])));
    assert!(rows.contains(&json!([b, 0, 5, 8, 8])));
    let mut changed = real.clone();
    put(&mut changed, b, 7);
    put(&mut changed, b + 1, 1);
    let r = report(&start, &changed, &real).unwrap();
    assert_eq!(r["samples"], data["samples"]);
    assert_eq!(r["missing"], data["missing"]);
    assert_eq!(r["unequal_pages"], 2);
    assert_eq!(r["equal"], false);
}

#[test]
fn invalid_entries_counter_wrap_bad_misses_and_missing_pins_fail_closed() {
    let f = fixture();
    assert!(report(&f, &f, &f[..P]).is_none());
    assert_eq!(report(&f, &f, &f).unwrap()["equal"], true);
    for (id, slot) in [(0, 1), (0, SLOTS + 1), (vt::FINE, 0), (vt::FINE + 1, 1)] {
        let mut bad = f.clone();
        put(&mut bad[P..], id, slot as u32);
        assert_eq!(report(&bad, &bad, &bad).unwrap()["equal"], false);
    }
    let mut changed = f.clone();
    put(&mut changed[P..], 0, (LOCKED + 1) as u32);
    assert_eq!(report(&f, &changed, &changed).unwrap()["equal"], false);
    put(&mut changed[P..], 1, (LOCKED + 1) as u32);
    assert_eq!(
        report(&changed, &changed, &changed).unwrap()["valid_table"],
        false
    );
    for index in [0, N, N + 1] {
        let mut bad = f.clone();
        put(&mut bad, index, 1);
        assert_eq!(report(&f, &bad, &bad).unwrap()["equal"], false);
        assert_eq!(report(&bad, &f, &f).unwrap()["equal"], false);
    }
}

#[test]
fn fully_occupied_table_still_counts_all_missed_requests() {
    let mut f = fixture();
    for slot in LOCKED..SLOTS {
        put(&mut f[P..], slot - LOCKED, (slot + 1) as u32);
    }
    let mut actual = f.clone();
    put(&mut actual, 0, 2);
    put(&mut actual, vt::PAGES, 19);
    put(&mut actual, N, 19);
    let r = report(&f, &actual, &actual).unwrap();
    assert_eq!(r["equal"], true);
    assert_eq!(r["missing"], json!([19, 19]));
    assert_eq!(r["rows"].as_array().unwrap().len(), SLOTS + 1);
}
