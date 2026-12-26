#![cfg(target_vendor = "apple")] // the backend that reorders
use super::*;
use wgpu_hal::metal::frame_order::{arrange, plan, Held, Outcome};

fn pass(label: &str) -> Held {
    Held { passes: vec![label.to_string()], ..Held::default() }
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
    held.insert(1, Held { copied: vec![7], ..Held::default() }); // copies: they stay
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
    let (order, did) = plan(&held, table(15));
    assert_eq!(did, vec![Outcome::Moved; 4]);
    once_each(&order, held.len());
    assert_eq!(order, [1, 2, 10, 3, 5, 0, 4, 6, 8, 7, 9, 11]);
}

#[test]
fn frame_order_each_bit_is_one_move_and_the_switch_leaves_the_strand_order() {
    let names = |mode| table(mode).iter().map(|m| m.what).collect::<Vec<_>>();
    assert_eq!(names(1), [SCALP_ORDER]);
    assert_eq!(names(2), [SUN_REQUESTS]);
    assert_eq!(names(4), [GROOM_ORDER]);
    assert_eq!(names(8), [LIT_FOG]);
    assert_eq!(names(LAUNCHED), [SCALP_ORDER, SUN_REQUESTS, LIT_FOG]);
    assert!(std::ptr::eq(table(3), table(3)), "the same table each frame: its counts go on");
}

#[test]
fn frame_order_takes_the_readback_behind_a_pass_along() {
    // as wgpu hands the sun requests over: a clear, the pass, its readback, then others' copies
    let clear = Held { copied: vec![1], ..Held::default() };
    let requests = Held { bound: vec![1, 2], ..pass(SUN_REQUESTS) };
    let readback = Held { copied: vec![1, 9], ..Held::default() };
    let others = Held { copied: vec![30], ..Held::default() };
    let held = vec![pass("city-late [small-tiles]"), clear, requests, readback, others, pass("radiance-cache-commit"), pass(BEFORE_CACHE)];
    let (order, did) = plan(&held, table(2));
    assert_eq!(did, [Outcome::Moved]);
    assert_eq!(order, [0, 1, 4, 5, 2, 3, 6]);
    // a later copy that touches the readback's target holds it, behind another pass's buffer
    let mut late = held.clone();
    late.insert(6, Held { copied: vec![9], ..Held::default() });
    assert_eq!(plan(&late, table(2)).1, [Outcome::Shared]);
}

#[test]
fn frame_order_no_list_names_its_own_pass_and_anchors_are_crossed_only_going_earlier() {
    for m in table(15) {
        assert!(!m.cross.contains(&m.what), "{}", m.what);
        assert_ne!(m.what, m.before);
    }
}

#[test]
fn frame_order_crosses_a_copy_only_when_it_shares_nothing_with_the_moved_pass() {
    let with = |copy: Held| {
        let mut held = frame(&HERE);
        held[1].bound = vec![10, 11];
        held.insert(3, copy);
        plan(&held, table(1)).1
    };
    assert_eq!(with(Held { copied: vec![20, 21], ..Held::default() }), [Outcome::Moved]);
    assert_eq!(with(Held { copied: vec![20, 11], ..Held::default() }), [Outcome::Shared]);
    // work nothing is known about
    assert_eq!(with(Held { other: true, ..Held::default() }), [Outcome::Shared]);
    // a copy in the same buffer as a pass that is on the list
    assert_eq!(with(Held { copied: vec![10], ..pass("Lumen probe trace") }), [Outcome::Shared]);
    // a moved pass that binds an array of resources crosses no copy at all
    let mut held = frame(&HERE);
    held[1].loose = true;
    held.insert(3, Held { copied: vec![20], ..Held::default() });
    assert_eq!(plan(&held, table(1)).1, [Outcome::Shared]);
}

#[test]
fn frame_order_keeps_unmade_buffers_behind_the_one_they_followed() {
    // (`--lazy-command-buffers`) unmade ones stand at 0, 3 and 4
    let labels = ["", "city-late [small-tiles]", SCALP_ORDER, "", "", "Lumen probe trace", BEFORE_CONTACT, "post"];
    let held: Vec<Held> = labels.iter().map(|l| if l.is_empty() { Held::default() } else { pass(l) }).collect();
    let made: Vec<bool> = labels.iter().map(|l| !l.is_empty()).collect();
    let order = arrange(&held, &made, |own| plan(own, table(1)).0).expect("nothing joined");
    assert_eq!(order, [0, 1, 5, 2, 3, 4, 6, 7]);
    once_each(&order, held.len());
    // (`--merge-command-buffers`) one without a buffer of its own that holds a pass
    let mut joined = held.clone();
    joined[3] = pass("rt-gi");
    assert_eq!(arrange(&joined, &made, |own| plan(own, table(1)).0), None);
}

#[test]
fn frame_order_cuts_are_parts_of_a_split_frame_and_of_a_whole_one() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::NOOP;
    descriptor.backend_options.noop.enable = true;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("the noop adapter");
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("the noop device");
    assert!(accepts("--frame-order"));
    let frame = |enc: &mut wgpu::CommandEncoder| {
        before(enc, SCALP_ORDER);
        after(enc, SCALP_ORDER);
        mark(enc, BEFORE_CONTACT);
        before(enc, "a pass no table names");
    };

    let pool = Arc::new(FinishPool::new(&device, 2));
    pool.arm();
    arm(&device, Some(pool.clone()));
    let mut enc = device.create_command_encoder(&Default::default());
    frame(&mut enc);
    disarm();
    assert_eq!(pool.take(enc).len(), 4, "three cuts, four parts of the split frame");

    arm(&device, None);
    let mut enc = device.create_command_encoder(&Default::default());
    frame(&mut enc);
    assert_eq!(take(enc).len(), 4);
    let mut enc = device.create_command_encoder(&Default::default());
    frame(&mut enc);
    assert_eq!(take(enc).len(), 1, "taken: no more cuts");
    assert!(accepts("--no-frame-order"));
}
