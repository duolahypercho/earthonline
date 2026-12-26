use super::*;
use std::collections::HashMap;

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
        format!("const LOOSE: u32 = {LOOSE}u;"),
        format!("loose_kind: array<atomic<u32>, {LOOSE}>,"),
        format!("loose: array<atomic<u32>, {LOOSE}>,"),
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
fn a_kind_takes_a_free_class_or_the_one_unseen_longest() {
    let (mut kinds, mut unseen) = ([0; KINDS], [0; KINDS]);
    assert_eq!(class_for(&kinds, &unseen, 0), Some(1));
    kinds[1] = 7;
    assert_eq!(class_for(&kinds, &unseen, 0), Some(2));
    (1..KINDS).for_each(|k| kinds[k] = k as u32 + 1);
    // all taken and all on screen of late: the kind waits
    assert_eq!(class_for(&kinds, &unseen, 0), None);
    unseen[4] = CLASS_REST - 1;
    assert_eq!(class_for(&kinds, &unseen, 0), None);
    (unseen[4], unseen[9], unseen[12]) = (CLASS_REST, CLASS_REST + 5, CLASS_REST + 5);
    assert_eq!(class_for(&kinds, &unseen, 0), Some(9));
    // a shader is being built for 9
    assert_eq!(class_for(&kinds, &unseen, 1 << 9), Some(12));
    assert_eq!(class_for(&kinds, &unseen, 1 << 9 | 1 << 12 | 1 << 4), None);
    // class 0 is every kind without one
    unseen[0] = u32::MAX;
    assert_eq!(class_for(&kinds, &unseen, !0), None);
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

/// The card test's way back to the first street, look by look: every class belongs to a kind
/// still on screen with a few pixels, and the kind that covers most of it has none.
#[test]
fn a_kind_covering_far_more_takes_the_class_of_the_least_and_keeps_it() {
    let kinds_at_start = {
        let mut kinds = [0; KINDS];
        (1..KINDS).for_each(|k| kinds[k] = 100 + k as u32);
        kinds
    };
    let n = kind_classes();
    let wait = claim_wait();
    // pixels by kind word: the classes' kinds 3, 4, 5.. and two kinds without a class
    let mut pixels: HashMap<u32, f32> = (1..=n).map(|k| (100 + k as u32, 2.0 + k as f32)).collect();
    pixels.insert(7, 680.0);
    pixels.insert(8, 1.0);
    let (mut kinds, mut held, mut claim) = (kinds_at_start, [0u32; KINDS], Claim::default());
    let mut taken = vec![];
    for look in 0..20 * wait {
        held.iter_mut().for_each(|h| *h += 1);
        let mut cover = [0.0; KINDS];
        (1..=n).for_each(|k| cover[k] = pixels[&kinds[k]]);
        let loose = pixels.iter().filter(|(k, _)| !kinds.contains(k)).map(|(&k, &w)| (k, w)).max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        let all = pixels.values().sum();
        if let Some(class) = claim.look(&kinds, &cover, &held, loose, all, 0, wait) {
            taken.push((look, class, kinds[class], loose.unwrap().0));
            kinds[class] = loose.unwrap().0;
            held[class] = 0;
        }
    }
    // the large kind takes class 1 (the fewest pixels) after waiting, once; nothing after it
    assert_eq!(taken, [(2 * wait - 2, 1, 101, 7)], "one change, and no kind changes back");

    // not for a kind that is only a little larger, small against the screen, or just arrived
    let cover: [f32; KINDS] = std::array::from_fn(|_| 10.0);
    let held = [wait; KINDS];
    let ask = |loose, all, held: &[u32; KINDS], busy| {
        let mut claim = Claim::default();
        (0..wait).filter_map(|_| claim.look(&kinds_at_start, &cover, held, Some(loose), all, busy, wait)).count()
    };
    assert_eq!(ask((7, 19.0), 100.0, &held, 0), 0, "not clearly more");
    assert_eq!(ask((7, 21.0), 100.0, &held, 0), 1);
    assert_eq!(ask((7, 21.0), 100_000.0, &held, 0), 0, "too little of the screen");
    assert_eq!(ask((7, 21.0), 100.0, &[wait - 1; KINDS], 0), 0, "every class just given");
    assert_eq!(ask((7, 21.0), 100.0, &held, !0), 0, "every class building");
    // a look without the claim starts the wait again
    let mut claim = Claim::default();
    for look in 0..4 * wait {
        let loose = (look % (wait - 1) != 0).then_some((7, 500.0));
        assert_eq!(claim.look(&kinds_at_start, &cover, &held, loose, 1000.0, 0, wait), None);
    }
}

/// The sort's counts as the shader delivers them: `frames` frames of it into one buffer, cleared
/// between them as the renderer clears it, then a look. `samples`: the pixels a frame samples,
/// as (place in `seen`, kind word + 1 of a kind without a class or 0, pixels).
fn counted(words: &mut [u32], frames: u64, samples: &[(usize, u32, u32)]) {
    for _ in 0..frames {
        words[FRAME_CLEAR.start as usize / 4..FRAME_CLEAR.end as usize / 4].fill(0);
        let (state, seen) = words.split_at_mut(STATE);
        for &(key, kind, n) in samples {
            seen[key] += n;
            if kind != 0 {
                let slot = HEAD + 3 * BINS + kind as usize % LOOSE;
                state[slot] = kind;
                state[slot + LOOSE] += n;
            }
        }
    }
}

/// Twice as many pixels as the least class, and a fiftieth of the city's, are enough: both counts
/// must add up over the same frames, or a kind without a class would need about thirty times.
#[test]
fn a_waiting_kind_and_the_classes_are_counted_over_the_same_frames() {
    let kinds: [u32; KINDS] = std::array::from_fn(|k| if k == 0 { 0 } else { 100 + k as u32 });
    let waiting = 7u32;
    // whether a kind without a class, `pixels` a frame, takes class 1 (`least` pixels a
    // frame) beside thirty classes of 1000
    let takes = |pixels: u32, least: u32| {
        // (one material: a place in `table` is its kind class)
        let mut samples = vec![(0, waiting, pixels)];
        samples.extend((1..=kind_classes()).map(|k| (k, 0, if k == 1 { least } else { 1000 })));
        let (mut weight, mut loose) = (HashMap::new(), HashMap::new());
        let mut words = vec![0u32; STATE + KINDS];
        let (mut claim, wait) = (Claim::default(), claim_wait());
        (0..2 * wait).find_map(|_| {
            counted(&mut words, LOOK_EVERY, &samples);
            tally(&words, &mut weight, &mut loose);
            // the look has its copy: `seen` and what adds up beside it start again
            words[LOOK_CLEAR.start as usize / 4..LOOK_CLEAR.end as usize / 4].fill(0);
            words[STATE..].fill(0);
            let mut cover = [0.0f32; KINDS];
            weight.iter().for_each(|(&key, &w)| cover[key as usize % KINDS] += w);
            let waiter = loose.iter().map(|(&k, &w)| (k, w)).next();
            claim.look(&kinds, &cover, &[wait; KINDS], waiter, cover.iter().sum(), 0, wait)
        })
    };
    // 3.2 % of the city and five times the least class
    assert_eq!(takes(1000, 200), Some(1));
    // 2.6 times as many, but not a fiftieth of the city
    assert_eq!(takes(520, 200), None);
    // 3.5 % of the city, but not twice as many
    assert_eq!(takes(1100, 600), None);
    // the renderer clears by these two ranges, and no other way
    let src = include_str!("../city_bins.rs");
    assert_eq!(src.matches("clear_buffer(&self.state,").count(), 3);
    assert_eq!(src.matches("clear_buffer(&self.state, FRAME_CLEAR.start,").count(), 2);
    assert_eq!(src.matches("clear_buffer(&self.state, LOOK_CLEAR.start,").count(), 1);
}
