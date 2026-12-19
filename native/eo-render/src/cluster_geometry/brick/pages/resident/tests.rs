use crate::cluster_geometry::{
    MISSING, PAGE_INDICES,
    brick::{
        BRICK_WORDS, Hit, Page, lookup,
        pages::{Cluster, Layout, Resident, Selection},
    },
    submission::{Key, Primitive},
};

#[test]
fn page_callbacks_follow_the_slot_through_eviction_short_write_and_return() {
    let p = Primitive {
        key: Key {
            source: "survey".into(),
            object: 190157,
            part: 5,
        },
        revision: [9; 32],
        scene_id: 742,
        original_material: 0,
        resolved_material: 31,
        rigid: false,
    };
    // Six complete 128-brick runs and 256 padding words per page. Give
    // every brick a distinct opaque payload so a swapped page cannot pass.
    const RUN: usize = 128;
    const USED: usize = 6 * RUN * BRICK_WORDS;
    let blocks: Vec<_> = (0..18 * RUN as u32)
        .map(|i| [i + 1, !i, i.reverse_bits(), i << 11, i ^ 0x51ab])
        .collect();
    let clusters: Vec<_> = blocks
        .chunks_exact(RUN)
        .enumerate()
        .map(|(id, bricks)| Cluster {
            cluster_id: id as u32,
            primitive: &p,
            bricks,
        })
        .collect();
    let mut cache = Resident::new(Layout::pack(&clusters).unwrap(), 2);
    assert_eq!(cache.layout().page_count(), 3);
    let select = |cluster_id| Selection {
        cluster_id,
        primitive: &p,
        deformation_key: 88,
    };
    let left = [8, 3, 11].map(select); // pages 1, 0, 1
    let right = [14, 11, 16].map(select); // pages 2, 1, 2

    // Physical slot, logical page, candidate generation, accepted words.
    // Missing the very last padding word still invalidates the whole slot.
    let mut writes = [
        (0, 1, 1, PAGE_INDICES),
        (1, 0, 1, PAGE_INDICES),
        (1, 2, 2, PAGE_INDICES - 1),
        (1, 2, 2, PAGE_INDICES),
        (1, 0, 3, PAGE_INDICES),
        (0, 1, 2, PAGE_INDICES),
    ]
    .into_iter();
    let mut upload = |slot: u32, page: Page<'_>| {
        let (s, logical, generation, accepted) = writes.next().expect("unexpected page upload");
        assert_eq!((slot, page.page, page.generation), (s, logical, generation));
        let first = logical as usize * USED;
        assert_eq!(page.words.len(), PAGE_INDICES);
        assert_eq!(
            &page.words[..USED],
            &blocks.as_flattened()[first..first + USED]
        );
        assert!(page.words[USED..].iter().all(|&w| w == 0));
        accepted
    };
    let first = cache.submit_pages(&left, 101, 2, &mut upload).unwrap();
    let old = Hit {
        key: &p.key,
        revision: p.revision,
        visible_slot: 1,
        entry: first[1],
        local_brick: 127,
        position_m: [0.75, 4.5, -0.5],
        reversed_depth: 0.21,
    };
    assert_eq!(
        lookup(&old, &p, &first, &[], &cache.pages()),
        Some(&blocks[4 * RUN - 1])
    );

    // A turn keeps page 1 warm even though the missing page comes first.
    assert!(cache.submit_pages(&right, 102, 1, &mut upload).is_none());
    assert_eq!(cache.pages()[0].page, 1);
    assert_eq!(cache.pages()[1].page, MISSING);
    assert!(cache.pages()[1].words.is_empty());
    assert!(lookup(&old, &p, &first, &[], &cache.pages()).is_none());
    assert!(
        cache
            .submit_pages(&right, 103, 0, |_, _| panic!("no upload budget"))
            .is_none()
    );

    let turned = cache.submit_pages(&right, 104, 1, &mut upload).unwrap();
    let binding = |e: &crate::cluster_geometry::brick::Entry| (e.slot, e.page, e.generation);
    assert_eq!(
        turned.iter().map(binding).collect::<Vec<_>>(),
        [(1, 2, 2), (0, 1, 1), (1, 2, 2)]
    );
    assert!(lookup(&old, &p, &first, &[], &cache.pages()).is_none());

    let back = cache.submit_pages(&left, 105, 1, &mut upload).unwrap();
    assert_eq!(binding(&back[1]), (1, 0, 3));
    // Same producer, slot, logical page and payload. Keeping the old frame
    // table here isolates the generation check from the frame serial check.
    assert!(lookup(&old, &p, &first, &[], &cache.pages()).is_none());
    let fresh = Hit {
        entry: back[1],
        ..old
    };
    assert_eq!(
        lookup(&fresh, &p, &back, &[], &cache.pages()),
        Some(&blocks[4 * RUN - 1])
    );

    assert!(cache.invalidate(1));
    let reloaded = cache.submit_pages(&left, 106, 1, &mut upload).unwrap();
    assert_eq!(
        reloaded.iter().map(binding).collect::<Vec<_>>(),
        [(0, 1, 2), (1, 0, 3), (0, 1, 2)]
    );
    let revoked = Hit {
        entry: back[0],
        visible_slot: 0,
        ..old
    };
    assert!(lookup(&revoked, &p, &back, &[], &cache.pages()).is_none());
    assert_eq!(writes.next(), None);
}
