use super::*;
use eo_landmarks::grove::{self, TEA_TREE, Tree, UNDERSTORY};

fn sources() -> Vec<LowSource> {
    let site = &grove::SITES[0];
    let tea = Tree {
        at: [8., 52., -21.],
        height: 4.5,
        radius: 2.6,
        species: TEA_TREE,
        seed: 232,
    };
    let trees = [
        tea,
        Tree {
            species: grove::MONTEREY_PINE,
            ..tea
        },
        Tree {
            species: UNDERSTORY,
            at: [12., 52., -20.],
            seed: 11,
            ..tea
        },
        Tree {
            at: [18., 51., -20.],
            seed: 33,
            ..tea
        },
    ];
    let (remaining, _) = grove::split_for_models(&trees);
    let mut landmark =
        grove::landmark4_with(site, [0.; 2], &remaining, &trees, &|_, _| Some(52.)).unwrap();
    let sources = grove::low_sources(site, &trees, &landmark).unwrap();
    assert_eq!(
        sources.iter().map(|s| s.ordinal).collect::<Vec<_>>(),
        [0, 2, 3]
    );
    assert_eq!(sources[0].trunks.end, sources[1].trunks.start);
    landmark
        .draws
        .iter_mut()
        .find(|d| d.key == "crowns")
        .unwrap()
        .mesh
        .indices[0] += 1;
    assert!(grove::low_sources(site, &trees, &landmark).is_none());
    sources
}

const OFF: Demand = Demand { camera: 0, c0: 0 };
const SUN: Demand = Demand { camera: 0, c0: 1 };
const EYE: Demand = Demand { camera: 2, c0: 0 };
fn stream(epoch: u64, atlas: bool) -> Stream {
    Stream::new(sources(), Materials::register(&mut vec![], atlas), 3, epoch).unwrap()
}
fn step(s: &mut Stream, serial: u64, d: [Demand; 3]) -> Frame {
    s.advance(
        serial,
        serial - 1,
        &d,
        &mut (2 * 1024 * 1024),
        &mut 32,
        |_| true,
    )
}
#[test]
fn ovate_geometry_publishes_with_root_weights_and_one_shared_slot() {
    let mut s = stream(7, false);
    let mut cook = GroveCook::with_ovate_blades(true);
    let tree = &s.sources()[1].tree;
    let fit = cook.cook(tree).unwrap();
    assert!(fit.ovate_blades);
    let uv = fit.mesh.uvs.clone();
    let joints = fit.joints.clone();
    let packed = Packed::new(fit, s.materials).unwrap();
    assert_eq!(packed.vertices.len(), 23433 - 1098);
    assert_eq!(packed.indices.len(), 54144 + 732 * 3);
    for joint in joints {
        let root = joint.root as usize;
        let support = packed.vertices[joint.support as usize];
        let leaf = &packed.vertices[root..root + 6];
        assert_eq!(leaf[0].pos, support.pos);
        assert_eq!(leaf[0].pad, support.pad);
        let start = f32::from_bits(support.pad);
        for (k, v) in leaf.iter().enumerate() {
            let w = f32::from_bits(v.pad);
            assert!((w - (start + (1. - start) * 0.4 * uv[root + k][1])).abs() <= 1e-6);
        }
    }
    let mut bad = cook.cook(tree).unwrap();
    bad.ovate_blades = false;
    assert!(Packed::new(bad, s.materials).is_none());

    for serial in 1..=5 {
        let f = step(&mut s, serial, [OFF, Demand { camera: 2, c0: 1 }, OFF]);
        if let Some(job) = f.job {
            assert_eq!(serial, 1);
            assert!(s.accept(job.cook(&mut cook)));
        }
        assert_eq!(f.pairs[1].is_some(), serial >= 4);
    }
}

#[test]
fn resident_pair_or_original() {
    let mut s = stream(1, true);
    let mut cook = GroveCook::default();
    let mut v = vec![];
    let mut i = vec![];
    for serial in 1..=6 {
        let mut bytes = 2 * 1024 * 1024;
        let mut writes = 32;
        let f = s.advance(
            serial,
            serial - 1,
            &[OFF, SUN, OFF],
            &mut bytes,
            &mut writes,
            |write| {
                match write {
                    CopySpan::Vertices { offset, bytes } => {
                        assert_eq!(offset, v.len());
                        v.extend_from_slice(bytes);
                    }
                    CopySpan::Indices { offset, bytes } => {
                        assert_eq!(offset, i.len());
                        i.extend_from_slice(bytes);
                    }
                }
                true
            },
        );
        assert!(2 * 1024 * 1024 - bytes <= MAX_COPY);
        assert_eq!(f.pairs[1].is_some(), serial >= 4);
        if serial >= 4 {
            assert!(s.replacement(&f, 1, true, true).is_some());
            assert!(s.replacement(&f, 1, true, false).is_none());
            assert!(s.replacement(&f, 1, false, true).is_none());
        }
        if serial == 1 {
            assert!(s.accept(f.job.unwrap().cook(&mut cook)));
        } else {
            assert!(f.job.is_none());
        }
        if serial > 4 {
            assert_eq!(writes, 32);
        }
    }
    assert_eq!((v.len(), i.len()), (23433 * 32, 54144 * 4));
    let original = cook.cook(&s.sources()[1].tree).unwrap();
    for joint in original.joints {
        let data = |ix: u32| &v[ix as usize * 32..][..32];
        let (a, b) = (data(joint.root), data(joint.support));
        assert_eq!(&a[..12], &b[..12]);
        assert_eq!(&a[28..], &b[28..]);
        assert_eq!(&a[16..20], &[0, 128, 255, 255]);
        assert_eq!(a[23], 255);
        assert_ne!(&a[24..28], &b[24..28]);
    }
    assert!(step(&mut s, 7, [OFF; 3]).pairs.iter().all(Option::is_none));
    assert!(step(&mut s, 8, [OFF, EYE, SUN]).pairs[1].is_some());
    let changed = step(&mut s, 9, [EYE, SUN, OFF]);
    assert!(changed.pairs.iter().all(Option::is_none));
    let result = changed.job.unwrap().cook(&mut cook);
    assert!(result.mesh.is_some());
    assert!(s.accept(result));
    for serial in 10..=13 {
        let frame = step(&mut s, serial, [EYE, SUN, OFF]);
        assert!(frame.pairs[1].is_none());
        assert_eq!(frame.pairs[0].is_some(), serial == 13);
    }
}
#[test]
fn cancelled_fill_atlas_failure_and_late_completion() {
    let mut cook = GroveCook::default();
    let mut s = stream(2, false);
    let d = [SUN, OFF, OFF];
    let job = step(&mut s, 1, d).job.unwrap();
    let completion = job.cook(&mut cook);
    assert!(completion.mesh.is_none());
    assert!(s.accept(completion));
    assert!(step(&mut s, 2, d).job.is_none());
    let d = [OFF, EYE, OFF];
    let stale = step(&mut s, 3, d).job.unwrap().cook(&mut cook);
    let mut fresh = stream(3, true);
    let current = step(&mut fresh, 3, d).job.unwrap().cook(&mut cook);
    assert!(!fresh.accept(stale));
    assert!(fresh.accept(current));
    let mut bytes = 67;
    let mut writes = 1;
    let f = fresh.advance(4, 3, &d, &mut bytes, &mut writes, |_| true);
    assert_eq!((bytes, writes), (3, 0));
    assert!(f.pairs[1].is_none());
    let f = fresh.advance(5, 3, &d, &mut 4096, &mut 1, |_| false);
    assert!(f.pairs[1].is_none());
    let no_reuse = fresh.advance(6, 3, &d, &mut 4096, &mut 1, |_| panic!());
    assert!(no_reuse.job.is_none());
    let retry = fresh.advance(7, 4, &d, &mut 4096, &mut 1, |_| panic!());
    assert!(retry.job.is_some());
    assert!(retry.pairs.iter().all(Option::is_none));
}
#[test]
fn bounded_pressure_pins_unretired_slots() {
    let mut rows = vec![];
    let reference = sources();
    for i in 0..40 {
        let mut src = reference[if i < 12 { 0 } else { 1 }].clone();
        src.ordinal = i;
        rows.push(src);
    }
    let mut s = Stream::new(rows, Materials::register(&mut vec![], true), 36, 17).unwrap();
    let mut cook = GroveCook::default();
    let mut demand = [SUN; 40];
    demand[..5].fill(EYE);
    let mut filled = 0;
    let mut last = None;
    for k in 1..=160 {
        let f = s.advance(k, 0, &demand, &mut (2 * 1024 * 1024), &mut 32, |span| {
            let (offset, end, limit) = match span {
                CopySpan::Vertices { offset, bytes } => {
                    (offset, offset + bytes.len(), VERTEX_BYTES)
                }
                CopySpan::Indices { offset, bytes } => {
                    (offset, offset + bytes.len(), SLOT_BYTES - VERTEX_BYTES)
                }
            };
            assert!(end <= 36 * limit && offset / limit == (end - 1) / limit);
            true
        });
        let current = f.pairs.iter().flatten().count();
        assert!((filled..=34).contains(&current));
        filled = current;
        if let Some(job) = f.job {
            assert!(s.accept(job.cook(&mut cook)));
        } else {
            last = Some(f);
        }
    }
    assert_eq!(filled, 34);
    let old = last.unwrap();
    assert_eq!(
        old.pairs
            .iter()
            .flatten()
            .map(|p| p.slot)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        34
    );
    demand[..6].fill(OFF);
    demand[34..].fill(EYE);
    for k in 161..=173 {
        let frame = s.advance(k, 0, &demand, &mut (2 * 1024 * 1024), &mut 32, |_| true);
        if let Some(job) = frame.job {
            assert!(s.accept(job.cook(&mut cook)));
        }
        assert!(s.replacement(&old, 7, true, true).is_none());
        assert!(frame.pairs.iter().flatten().count() <= 30);
    }
    let mut current = 0;
    for k in 174..=200 {
        let frame = s.advance(k, k - 1, &demand, &mut (2 * 1024 * 1024), &mut 32, |_| true);
        current = frame.pairs.iter().flatten().count();
        if let Some(job) = frame.job {
            assert!(s.accept(job.cook(&mut cook)));
        }
    }
    assert_eq!(current, 34);
}

#[test]
fn worker_backpressure_does_not_block_future_admission() {
    let mut s = stream(9, true);
    let job = step(&mut s, 1, [OFF, EYE, OFF]).job.unwrap();
    assert!(step(&mut s, 2, [SUN, OFF, OFF]).job.is_none());
    assert!(!s.accept(job.decline()));
    let job = step(&mut s, 3, [SUN, OFF, OFF]).job.unwrap();
    assert!(s.accept(job.decline()));
    assert!(step(&mut s, 4, [SUN, OFF, OFF]).job.is_some());
}
