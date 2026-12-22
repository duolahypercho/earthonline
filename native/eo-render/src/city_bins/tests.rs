use super::*;

#[test]
fn city_bins_follow_the_last_switch() {
    let [on, off] = SWITCHES;
    assert!(accepts(on) && accepts(off) && !accepts("--city"));
    assert!(!requested(["--play"].iter()));
    assert!(requested([off, on].iter()));
    assert!(!requested([on, off].iter()));
}

#[test]
fn the_sorting_shader_validates_and_shares_its_sizes() {
    let src = crate::wgsl!("../city_bins.wgsl");
    crate::cache_visibility_test::validate(src);
    for line in [
        format!("const KINDS: u32 = {KINDS}u;"),
        format!("const BINS: u32 = {BINS}u;"),
        format!("kinds: array<vec4<u32>, {}>,", KINDS / 4),
        format!("lists: array<vec4<u32>, {}>,", 2 * LISTS.len()),
        format!("count: array<atomic<u32>, {BINS}>,"),
        format!("next: array<atomic<u32>, {BINS}>,"),
        format!("first: array<u32, {BINS}>,"),
        // a group of 64 pixels finds at most that many faces, and each invocation looks after one bin
        format!("var<workgroup> found: array<vec2<u32>, {BINS}>;"),
    ] {
        assert_eq!(src.matches(&line).count(), 1, "{line}");
    }
    let module = wgpu::naga::front::wgsl::parse_str(src).unwrap();
    let size = |name: &str| {
        let (_, t) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap();
        t.inner.size(module.to_ctx()) as usize
    };
    assert_eq!(size("Params"), size_of::<Params>());
    assert_eq!(size("State"), 4 * STATE);
}

#[test]
fn every_list_has_its_own_regions_and_words() {
    let mut regions: Vec<_> = LISTS.iter().flat_map(|l| l.regions).collect();
    regions.sort_unstable();
    // (region 1 is the see-through glass)
    assert_eq!(regions, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    let mut words: Vec<_> = LISTS.iter().flat_map(|l| l.words).collect();
    words.sort_unstable();
    words.dedup();
    assert_eq!(words.len(), 14);
    assert!(words.iter().all(|w| (*w as u64) < crate::COUNTER_WORDS as u64 && *w != 1));
}
