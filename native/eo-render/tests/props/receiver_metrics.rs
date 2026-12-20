//! Readback criteria shared by the isolated device fixture and the CPU controls.
#[derive(Default, Debug)]
pub(super) struct Receiver {
    pub shared: usize,
    pub darkened: usize,
    pub moved: usize,
    pub unrestored: usize,
    pub static_drift: usize,
}

// Only accept pixels that hit the original bare slab in every phase. Camera
// silhouettes and their disocclusions can never count as moving shade.
pub(super) fn compare(frames: [(&[f32], &[f32]); 6]) -> Receiver {
    let len = frames[0].0.len();
    for (depth, light) in frames {
        assert_eq!((depth.len(), light.len()), (len, len));
        assert!(depth.iter().chain(light).all(|v| v.is_finite()));
    }
    let mut stats = Receiver::default();
    for i in 0..len {
        let z = frames[0].0[i];
        if z <= 0.0 || frames.iter().any(|(d, _)| d[i] != z) {
            continue;
        }
        let [base, a, b, repeat, still_a, still_b] = frames.map(|(_, light)| light[i]);
        stats.shared += 1;
        stats.darkened += usize::from(base - a > 0.02);
        stats.moved += usize::from(base - a.min(b) > 0.02 && (a - b).abs() > 0.01);
        stats.unrestored += usize::from((a - repeat).abs() > 0.001);
        stats.static_drift += usize::from((still_a - still_b).abs() > 0.001);
    }
    stats
}

#[test]
fn nanite_foliage_receiver_rejects_geometry_sky_and_disocclusion() {
    let slab = [0.0, 0.5, 0.5, 0.5, 0.5, 0.5];
    let z1 = [0.0, 0.8, 0.8, 0.5, 0.5, 0.5];
    let z2 = [0.0, 0.8, 0.5, 0.8, 0.5, 0.5];
    let lit = [1.0; 6];
    let shade = [0.1; 6];
    let a = compare([
        (&slab, &lit),
        (&z1, &shade),
        (&z2, &lit),
        (&z1, &shade),
        (&z1, &shade),
        (&z1, &shade),
    ]);
    assert_eq!(
        (a.shared, a.darkened, a.moved, a.unrestored, a.static_drift),
        (2, 2, 2, 0, 0)
    );
    let b = compare([
        (&slab, &lit),
        (&z1, &shade),
        (&z2, &shade),
        (&z1, &lit),
        (&z1, &shade),
        (&z1, &lit),
    ]);
    assert_eq!((b.moved, b.unrestored, b.static_drift), (0, 2, 2));
}
