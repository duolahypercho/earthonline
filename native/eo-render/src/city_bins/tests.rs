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

#[test]
fn marks_count_a_coarse_range_only_where_an_object_has_one() {
    use crate::scene::{LOD_ALWAYS, LOD_AUTHORED_DETAIL, LOD_FAR, LOD_KIT_NEAR, LOD_TERRAIN};
    let object = |lod_role, index_count, far_index_count| GpuObject { lod_role, index_count, far_index_count, ..bytemuck::Zeroable::zeroed() };
    // (a far box's colours, a kit's glass mark)
    let others = [object(LOD_ALWAYS, 96, 0x0162_0032), object(LOD_FAR, 97, 0x71a2_060d), object(LOD_KIT_NEAR, 3, u32::MAX)];
    assert_eq!(mark_words(&others, 0), 1 + 2 + 1 + 3);
    let coarse = [object(LOD_TERRAIN, 96, 960), object(LOD_AUTHORED_DETAIL, 960, 96), object(LOD_TERRAIN, 0, 96)];
    assert_eq!(mark_words(&coarse, 97), 10 + 10 + 1 + 2 + 3);
}
