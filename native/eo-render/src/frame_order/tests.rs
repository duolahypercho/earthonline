use super::*;
use wgpu_hal::metal::frame_order::{plan, Held, Outcome};

fn pass(label: &str) -> Held {
    Held { passes: vec![label.to_string()], other: false }
}

fn frame(labels: &[&str]) -> Vec<Held> {
    labels.iter().map(|l| pass(l)).collect()
}

const HERE: [&str; 7] = ["city-late [small-tiles]", SCALP_ORDER, "Lumen closest depth", "Lumen probe trace", "rt-composite", BEFORE_CONTACT, "post"];

fn once_each(order: &[usize], n: usize) {
    let mut seen = order.to_vec();
    seen.sort_unstable();
    assert_eq!(seen, (0..n).collect::<Vec<_>>(), "every command buffer once");
}

#[test]
fn frame_order_off_has_no_table_and_cuts_nothing() {
    assert!(table(0).is_empty());
    let held = frame(&HERE);
    let (order, did) = plan(&held, table(0));
    assert_eq!(order, (0..held.len()).collect::<Vec<_>>());
    assert!(did.is_empty());
    for label in HERE {
        assert_eq!(cuts(table(0), label), (false, false));
    }
}

#[test]
fn frame_order_one_moves_the_scalp_order_before_its_anchor() {
    let held = frame(&HERE);
    let (order, did) = plan(&held, table(1));
    assert_eq!(did, [Outcome::Moved]);
    assert_eq!(order, [0, 2, 3, 4, 1, 5, 6]);
    once_each(&order, held.len());
    assert_eq!(cuts(table(1), SCALP_ORDER), (true, true));
    assert_eq!(cuts(table(1), BEFORE_CONTACT), (true, false));
    assert_eq!(cuts(table(1), LIT_FOG), (false, false));
}

#[test]
fn frame_order_keeps_today_for_a_pass_it_does_not_know() {
    let mut labels = HERE.to_vec();
    labels.insert(3, "a pass of next week");
    let held = frame(&labels);
    let (order, did) = plan(&held, table(1));
    assert_eq!(did, [Outcome::Unknown("a pass of next week".into())]);
    assert_eq!(order, (0..held.len()).collect::<Vec<_>>());
    // a pass without a label is not on any list
    labels[3] = "?";
    assert!(matches!(plan(&frame(&labels), table(1)).1[0], Outcome::Unknown(_)));
    // nor is a reader of what the moved pass writes
    labels[3] = "scalp stacks shade";
    assert!(matches!(plan(&frame(&labels), table(1)).1[0], Outcome::Unknown(_)));
}

#[test]
fn frame_order_refuses_a_missing_or_doubled_label_and_a_shared_buffer() {
    let without = |l: &str| frame(&HERE.iter().copied().filter(|x| *x != l).collect::<Vec<_>>());
    assert_eq!(plan(&without(SCALP_ORDER), table(1)).1, [Outcome::Absent]);
    assert_eq!(plan(&without(BEFORE_CONTACT), table(1)).1, [Outcome::NoAnchor]);
    for twice in [SCALP_ORDER, BEFORE_CONTACT] {
        let mut labels = HERE.to_vec();
        labels.push(twice);
        let held = frame(&labels);
        let (order, did) = plan(&held, table(1));
        assert_eq!(did, [Outcome::Twice]);
        assert_eq!(order, (0..held.len()).collect::<Vec<_>>());
    }
    let mut held = frame(&HERE);
    held[1].passes.push("scalp stacks shade".into());
    assert_eq!(plan(&held, table(1)).1, [Outcome::NotAlone]);
    let mut held = frame(&HERE);
    held[5].passes.insert(0, "city-rest [small-tiles]".into());
    assert_eq!(plan(&held, table(1)).1, [Outcome::NotAlone]);
}

#[test]
fn frame_order_takes_wgpus_empty_buffers_along_and_leaves_its_copies() {
    let mut held = frame(&HERE);
    held.insert(1, Held::default()); // an empty buffer of the scalp's encoder
    held.insert(1, Held { passes: Vec::new(), other: true }); // copies: they stay
    let (order, did) = plan(&held, table(1));
    assert_eq!(did, [Outcome::Moved]);
    once_each(&order, held.len());
    assert_eq!(order, [0, 1, 4, 5, 6, 2, 3, 7, 8]);
}

#[test]
fn frame_order_all_moves_apply_one_after_another() {
    let held = frame(&[
        GROOM_ORDER,
        "shadow-cull",
        "city-late [small-tiles]",
        "hzb+cull-late",
        SUN_REQUESTS,
        "radiance-cache-commit",
        BEFORE_CACHE,
        SCALP_ORDER,
        "Lumen probe trace",
        BEFORE_CONTACT,
        LIT_FOG,
        "post",
    ]);
    // (`shadow-cull` comes before the fog's anchor, so the fog does not cross it)
    let (order, did) = plan(&held, table(2));
    assert_eq!(did, vec![Outcome::Moved; 4]);
    once_each(&order, held.len());
    assert_eq!(order, [1, 2, 10, 3, 5, 0, 4, 6, 8, 7, 9, 11]);
}

#[test]
fn frame_order_no_list_names_its_own_pass_and_anchors_are_crossed_only_going_earlier() {
    for m in table(2) {
        assert!(!m.cross.contains(&m.what), "{}", m.what);
        assert_ne!(m.what, m.before);
    }
}
