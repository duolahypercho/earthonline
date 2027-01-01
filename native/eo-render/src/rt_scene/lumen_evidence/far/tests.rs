use super::*;

#[test]
fn lumen_far_field_requires_native_misses_and_same_draw_reflections() {
    let before = View {
        enabled: true,
        reflections: Some(5),
    };
    let after = View {
        enabled: true,
        reflections: Some(6),
    };
    let disabled = View::default();
    let ok = |words: [u32; WORDS], a, b| validate(bytemuck::cast_slice(&words), 10, a, b).is_ok();
    let sample = [10, 4, 3, 2, 8, 7, 5, 4];
    assert!(ok(sample, before, after));
    let row = report(bytemuck::cast_slice(&sample));
    assert_eq!(row["diffuse_probes"]["misses"], 6);
    assert_eq!(row["reflections"]["used"], 5);
    assert_eq!(row["reflections"]["changed"], 4);
    assert!(ok([0; WORDS], disabled, disabled));
    assert!(ok([10, 0, 0, 0, 0, 0, 0, 0], before, before));
    assert!(!ok(sample, before, before));
    assert!(!ok(sample, disabled, disabled));
    assert!(!ok([0; WORDS], before, disabled));
    assert!(!ok([11, 0, 0, 0, 0, 0, 0, 0], before, after));
    assert!(!ok([10, 1, 2, 1, 0, 0, 0, 0], before, after));
    assert!(!ok([0, 0, 0, 0, 3, 2, 1, 2], before, after));
    assert!(validate(&[0; 16], 10, before, after).is_err());
}
