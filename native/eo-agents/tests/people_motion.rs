//! Verify the motion packs against the shared 55-joint target rig.
//! Mesh grounding checks additionally use the optional MetaHuman actor pack.

use eo_agents::motion::{self, Family, Manifest, ROLES, STYLES};
use eo_agents::skeleton::{self, BakeSrc, BipSkeleton, JOINTS};
use glam::{Vec3, Vec4};
use std::path::PathBuf;

struct Copies {
    clips: PathBuf,
    styles: PathBuf,
    source: BipSkeleton,
}

fn copies() -> Option<Copies> {
    let roots = motion::MotionRoots::from_env();
    let (Some(clips), Some(styles)) = (roots.clips, roots.styles) else {
        eprintln!("missing clips or styles, skipping");
        return None;
    };
    let source = crate::hero_rig::motion_source(&clips, "f-idle-neutral-01");
    Some(Copies { clips, styles, source })
}

fn groups() -> [(String, BipSkeleton); 2] {
    ["female", "male"].map(|id| (id.into(), eo_agents::humans::bind()))
}

fn actor_mesh() -> Option<eo_agents::library::Library> {
    let root = crate::hero_rig::actor_pack()?;
    Some(crate::hero_rig::attach_actor(eo_agents::library::Library::default(), &root))
}

fn idx(name: &str) -> usize {
    JOINTS.iter().position(|(b, _)| *b == name).unwrap_or_else(|| panic!("no joint {name}"))
}

/// A joint's position at `frame` of a table (its bind position through the frame's matrix).
fn at(rows: &[[f32; 4]], sk: &BipSkeleton, frame: usize, k: usize) -> Vec3 {
    let n = JOINTS.len();
    let p = sk.pos[k].extend(1.0);
    let r = &rows[(frame * n + k) * 3..(frame * n + k) * 3 + 3];
    Vec3::new(Vec4::from(r[0]).dot(p), Vec4::from(r[1]).dot(p), Vec4::from(r[2]).dot(p))
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn elbow_bend(rows: &[[f32; 4]], sk: &BipSkeleton, f: usize, side: &str) -> f32 {
    let (u, e, h) = (at(rows, sk, f, idx(&format!("Bip01 {side} UpperArm"))), at(rows, sk, f, idx(&format!("Bip01 {side} Forearm"))), at(rows, sk, f, idx(&format!("Bip01 {side} Hand"))));
    (e - u).normalize().angle_between((h - e).normalize()).to_degrees()
}

/// A point fixed to joint `k` (`offset` from its bind position, bind frame) at `frame`.
fn at_point(rows: &[[f32; 4]], k: usize, frame: usize, p: Vec3) -> Vec3 {
    let n = JOINTS.len();
    let p = p.extend(1.0);
    let r = &rows[(frame * n + k) * 3..(frame * n + k) * 3 + 3];
    Vec3::new(Vec4::from(r[0]).dot(p), Vec4::from(r[1]).dot(p), Vec4::from(r[2]).dot(p))
}

/// The closer hand's knuckles to the nearer ear (7.5 cm to the side of and
/// 5 cm above the head joint at bind, moving with the head), metres.
fn hand_to_head(rows: &[[f32; 4]], sk: &BipSkeleton, f: usize) -> f32 {
    let h = idx("Bip01 Head");
    let ears = [at_point(rows, h, f, sk.pos[h] + Vec3::new(0.075, 0.05, 0.0)), at_point(rows, h, f, sk.pos[h] + Vec3::new(-0.075, 0.05, 0.0))];
    ["L", "R"].iter().flat_map(|s| { let k = at(rows, sk, f, idx(&format!("Bip01 {s} Finger2"))); ears.map(|e| (k - e).length()) }).fold(f32::MAX, f32::min)
}

#[test]
fn manifests_pin_the_sources() {
    let c = Manifest::clips().unwrap();
    assert_eq!(c.files.iter().filter(|f| f.path.starts_with("objects/")).count(), 326, "every Bip01 in-place clip is listed");
    // (`--people-idles` adds `MORE_IDLES` after `ROLES`; `lounge_motions` adds `LOUNGE_ROLES`.)
    for r in motion::roles_all(true, false, true) {
        for id in r.clips() {
            assert!(c.file(&motion::clip_file(id)).is_some(), "{id} has no digest");
        }
        assert!(r.fps * r.seconds >= 60.0 && r.slot >= 1 && r.slot <= 3, "{}", r.name);
    }
    assert_eq!(motion::roles(false).len(), ROLES.len(), "without --people-idles the roles are as before");
    assert_eq!(motion::roles_all(false, false, false).len(), ROLES.len(), "without lounge_motions roles stay identical to ROLES");
    for f in [Family::Idle, Family::Wait, Family::Talk, Family::Listen, Family::Call, Family::Text, Family::Wave, Family::Point, Family::Sit, Family::Photo] {
        assert!(ROLES.iter().any(|r| r.family == f), "no loop for {f:?}");
    }
    for f in [Family::LieBack, Family::LieSide, Family::LieStomach, Family::SitLounge] {
        assert!(motion::LOUNGE_ROLES.iter().any(|r| r.family == f), "no lounge loop for {f:?}");
    }
    let s = Manifest::styles().unwrap();
    for (style, _) in STYLES {
        assert!(s.file(&motion::style_file(style)).is_some(), "{style} has no digest");
    }
    assert!(c.file("LICENSES.md").is_some() && s.file("LICENSES.md").is_some());
}

#[test]
fn styles_cut_clean_cycles() {
    let Some(styles) = motion::MotionRoots::from_env().styles else { return };
    let m = Manifest::styles().unwrap();
    let mut left_out = vec![];
    for (style, phone) in STYLES {
        let c = match motion::load_style(&styles, &m, style, phone) {
            Ok(c) => c,
            Err(e) => {
                println!("{style:<16} left out: {e:#}");
                left_out.push(style);
                continue;
            }
        };
        println!("{style:<16} cycle {:.2} s from {:6.1} s, {:.2} m, {:.2} m/s, {} cycles in the take, turn {:.1} deg, stride x {:.2}", c.seconds, c.from_s, c.stride, c.speed, c.cycles, c.turn_deg, c.stride_scale);
        assert_eq!(c.frames.len(), motion::WALK_FRAMES as usize + 1);
        assert_eq!(c.frames[0].0, c.frames[motion::WALK_FRAMES as usize].0, "{style}: the loop is closed");
        assert!((0.6..1.7).contains(&c.seconds) && (0.5..2.2).contains(&c.stride) && (0.3..2.2).contains(&c.speed), "{style}: {:.2} s, {:.2} m", c.seconds, c.stride);
        // In place: the hips' offset stays near the cycle's line.
        for (_, off) in &c.frames {
            assert!(off.x.abs() < 0.2 && off.z.abs() < 0.2, "{style}: hips {off}");
        }
    }
    assert!(left_out.len() <= 3, "styles with no clean cycle: {left_out:?}");
}

/// Every role and style on each clip set: standing on the ground,
/// relaxed idle arms, the phone at the ear, walks that plant, seamless loops.
#[test]
fn clips_and_walks_on_every_group() {
    let Some(cp) = copies() else { return };
    let cm = Manifest::clips().unwrap();
    let sm = Manifest::styles().unwrap();
    // every role, `--people-idles`' `MORE_IDLES` with them.
    let roles = motion::roles(true);
    let mut ids: Vec<&str> = roles.iter().flat_map(|r| r.clips()).collect();
    ids.sort_unstable();
    ids.dedup();
    let clips: Vec<motion::RbClip> = ids.iter().map(|id| motion::load_rb_clip(&cp.clips, &cm, id).unwrap_or_else(|e| panic!("{id}: {e:#}"))).collect();
    let clip = |id: &str| clips.iter().find(|c| c.id == id).unwrap();
    // Each window inside its clips, clear of the held last pose.
    for r in &roles {
        for (id, start) in [(r.female, r.start_s), (r.male, r.start_m)] {
            let c = clip(id);
            assert!(start >= 0.2 && c.start + motion::role_needs_s(r, id) <= c.clip.duration, "{} {id}: window {start}+{} s in a {:.2} s clip", r.name, r.seconds, c.clip.duration);
        }
    }
    let mut styles: Vec<motion::StyleCycle> = STYLES.iter().filter_map(|(s, p)| motion::load_style(&cp.styles, &sm, s, *p).ok()).collect();
    motion::level_heads(&mut styles);
    let gs = groups();
    println!("{} clip groups: {}", gs.len(), gs.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>().join(", "));
    assert!(gs.len() >= 2);
    for (id, sk) in &gs {
        let female = id == "female";
        let mut srcs: Vec<BakeSrc> = styles.iter().map(|c| BakeSrc::Style { cycle: c }).collect();
        let role_frames: Vec<u32> = roles.iter().map(|r| (r.seconds * r.fps).round() as u32 + 1).collect();
        for (r, role) in roles.iter().enumerate() {
            srcs.push(BakeSrc::Clip { clip: clip(if female { role.female } else { role.male }), role, frames: role_frames[r], layer: role.layer(female).map(|(id, _)| clip(id)) });
        }
        let b = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, false, false, false, false).unwrap();
        assert!(b.rows.iter().all(|r| r.iter().all(|x| x.is_finite())));
        // Frame ranges of each stretch.
        let mut first = vec![];
        let mut f = 0;
        let mut lens = vec![];
        for s in &srcs {
            let n = match s {
                BakeSrc::Style { .. } => motion::WALK_FRAMES as usize + 1,
                BakeSrc::Clip { frames, .. } => *frames as usize,
                BakeSrc::Vehicle { .. } | BakeSrc::HoldCycle { .. } => unreachable!("this fixture builds locomotion and social clips"),
            };
            first.push(f);
            lens.push(n);
            f += n;
        }
        assert_eq!(b.rows.len(), f * JOINTS.len() * 3);
        let pelvis = idx("Bip01 Pelvis");
        println!("== {id} ({}), pelvis {:.3} m", if female { "women" } else { "men" }, sk.pos[pelvis].y);
        for (i, s) in srcs.iter().enumerate() {
            assert!(b.lifts[i].abs() < 0.15, "{id} stretch {i}: lift {}", b.lifts[i]);
            let (a, n) = (first[i], lens[i]);
            let frames = a..a + n;
            match s {
                BakeSrc::Vehicle { .. } | BakeSrc::HoldCycle { .. } => unreachable!("this fixture builds locomotion and social clips"),
                BakeSrc::Style { cycle } => {
                    let (stride, slide) = b.strides[i].unwrap_or_else(|| panic!("{id} {}: no planted foot", cycle.name));
                    let scaled = cycle.stride * cycle.stride_scale * sk.pos[pelvis].y / cycle.nodes.iter().find(|n| n.name == "Hips").unwrap().t.y;
                    println!("  walk {:<16} stride {stride:.3} m (by leg length {scaled:.3}), natural {:.2} m/s, median slide {:.1} % (lift {:+.3})", cycle.name, stride / cycle.seconds, slide * 100.0, b.lifts[i]);
                    assert!((stride / scaled - 1.0).abs() < 0.3, "{id} {}: stride {stride} against {scaled}", cycle.name);
                    assert!(slide < 0.3, "{id} {}: slide {slide}", cycle.name);
                }
                BakeSrc::Clip { role, .. } => {
                    let name = role.name;
                    let bend: Vec<f32> = frames.clone().map(|f| 0.5 * (elbow_bend(&b.rows, sk, f, "L") + elbow_bend(&b.rows, sk, f, "R"))).collect();
                    let ear: Vec<f32> = frames.clone().map(|f| hand_to_head(&b.rows, sk, f)).collect();
                    let nearest = ear.iter().enumerate().min_by(|x, y| x.1.total_cmp(y.1)).map(|(k, _)| k as f32 / n as f32).unwrap_or(0.0);
                    let hand_y: Vec<f32> = frames.clone().map(|f| at(&b.rows, sk, f, idx("Bip01 L Hand")).y.max(at(&b.rows, sk, f, idx("Bip01 R Hand")).y) - at(&b.rows, sk, f, pelvis).y).collect();
                    let hand_x: Vec<f32> = frames.clone().map(|f| (at(&b.rows, sk, f, idx("Bip01 L Hand")) - at(&b.rows, sk, f, idx("Bip01 L Thigh"))).x).collect();
                    let hand_z: Vec<f32> = frames.clone().map(|f| (at(&b.rows, sk, f, idx("Bip01 L Hand")) - at(&b.rows, sk, f, pelvis)).z).collect();
                    println!(
                        "  {name:<11} elbows {:4.1} deg, knuckles to ear median {:.3} m (min {:.3}, max {:.3}), higher hand {:+.3} m over the pelvis, left hand {:+.3} m out of the thigh, {:+.3} m ahead (lift {:+.3}), nearest the ear at phase {nearest:.2}",
                        median(bend.clone()), median(ear.clone()), ear.iter().cloned().fold(f32::MAX, f32::min), ear.iter().cloned().fold(0.0, f32::max), median(hand_y.clone()), median(hand_x), median(hand_z), b.lifts[i]
                    );
                    if let BakeSrc::Clip { role, .. } = s {
                        if role.family == Family::Idle {
                            assert!(median(bend) > 8.0, "{id} {}: the elbows hang straight", role.name);
                            // (`--people-idles`' stances with the hands at the hips or in
                            // front, and a hand to the face or the head: the stance itself)
                            if !matches!(role.name, "hips" | "hands-rest" | "hands-front" | "touch-face" | "scratch-head") {
                                assert!(median(hand_y) < 0.0, "{id} {}: a hand above the pelvis", role.name);
                            }
                        }
                        if role.family == Family::Call {
                            assert!(median(ear.clone()) < 0.12, "{id} {}: the knuckles are {:.3} m from the ear", role.name, median(ear));
                        }
                        // The players' emotes hold the pose they are named for over most of the loop.
                        let share = |ok: &dyn Fn(usize) -> bool| frames.clone().filter(|f| ok(*f)).count() as f32 / n as f32;
                        let head = |f: usize| at(&b.rows, sk, f, idx("Bip01 Head"));
                        let hand = |f: usize, s: &str| at(&b.rows, sk, f, idx(&format!("Bip01 {s} Hand")));
                        let pel = |f: usize| at(&b.rows, sk, f, pelvis);
                        let reach = |f: usize, s: &str| (hand(f, s) - pel(f)).x.hypot((hand(f, s) - pel(f)).z);
                        let eyes = |f: usize| (at(&b.rows, sk, f, idx("Bip01 LEye")) + at(&b.rows, sk, f, idx("Bip01 REye"))) * 0.5;
                        // The index finger's bend (degrees between its first and last segments) against the middle finger's.
                        let bend3 = |f: usize, n: &str| {
                            let (a0, a1, a2) = (at(&b.rows, sk, f, idx(&format!("Bip01 R Finger{n}"))), at(&b.rows, sk, f, idx(&format!("Bip01 R Finger{n}1"))), at(&b.rows, sk, f, idx(&format!("Bip01 R Finger{n}2"))));
                            let h = at(&b.rows, sk, f, idx("Bip01 R Hand"));
                            (a0 - h).normalize().angle_between((a2 - a1).normalize()).to_degrees()
                        };
                        let held = match role.family {
                            // One hand up (the right, above the head), the other down by the hip, the forearm swinging.
                            Family::Wave => {
                                let lateral: Vec<f32> = frames.clone().map(|f| (hand(f, "R") - head(f)).x).collect();
                                let swing = lateral.iter().cloned().fold(f32::MIN, f32::max) - lateral.iter().cloned().fold(f32::MAX, f32::min);
                                println!("  {name:<11} the waving hand swings {swing:.2} m across");
                                assert!(swing > 0.12, "{id} wave: the hand swings only {swing:.2} m");
                                Some(("the right hand above the head, the left below the pelvis", share(&|f| hand(f, "R").y > head(f).y && hand(f, "L").y < pel(f).y)))
                            }
                            Family::Point => {
                                let (ix, mid) = (median(frames.clone().map(|f| bend3(f, "1")).collect()), median(frames.clone().map(|f| bend3(f, "2")).collect()));
                                println!("  {name:<11} index bent {ix:.0} deg, middle {mid:.0} deg");
                                assert!(ix < 30.0 && mid > ix + 60.0, "{id} point: index {ix:.0} deg, middle {mid:.0} deg");
                                Some(("an arm held out 0.5 m at shoulder height", share(&|f| ["L", "R"].iter().any(|s| reach(f, s) > 0.5 && hand(f, s).y > head(f).y - 0.35))))
                            }
                            // The selfie: the right hand 0.3 to 0.6 m from the eyes, out in front, within 0.2 m of their height, the left down.
                            Family::Photo => Some(("the phone hand held out before the face", {
                                let d: Vec<Vec3> = frames.clone().map(|f| hand(f, "R") - eyes(f)).collect();
                                println!("  {name:<11} the phone hand from the eyes: {:+.2} right, {:+.2} up, {:+.2} ahead (median)", -median(d.iter().map(|v| v.x).collect()), median(d.iter().map(|v| v.y).collect()), median(d.iter().map(|v| v.z).collect()));
                                share(&|f| {
                                let d = hand(f, "R") - eyes(f);
                                (0.3..0.6).contains(&d.length()) && d.z > 0.15 && d.y.abs() < 0.2 && hand(f, "L").y < pel(f).y
                            })
                            })),
                            Family::Sit => Some(("the pelvis 0.2 m under standing", share(&|f| pel(f).y < sk.pos[pelvis].y - 0.2))),
                            _ => None,
                        };
                        if let Some((what, k)) = held {
                            println!("  {name:<11} {what}: {:.0} % of the loop", k * 100.0);
                            assert!(k >= 0.6, "{id} {}: {what} in only {:.0} % of the loop", role.name, k * 100.0);
                        }
                        // The seam: no bigger a step than the loop's own.
                        let step = |f: usize| -> f32 { (0..JOINTS.len()).map(|k| (at(&b.rows, sk, f + 1, k) - at(&b.rows, sk, f, k)).length()).fold(0.0, f32::max) };
                        let steps: Vec<f32> = (a..a + n - 1).map(step).collect();
                        let seam = steps[steps.len() - 1].max(steps[0]);
                        let mut sorted = steps.clone();
                        sorted.sort_by(f32::total_cmp);
                        // The seam is a step of the clip itself (the window's end into the cross-faded start).
                        let max = sorted[sorted.len() - 1];
                        assert!(seam <= 1.0001 * max && seam < 0.25, "{id} {}: seam step {seam} against the loop's largest {max}", role.name);
                    }
                }
            }
        }
    }
}

#[test]
fn proportion_groups_with_the_motions() {
    let Some(cp) = copies() else { return };
    let other = crate::hero_rig::motion_source(&cp.clips, "m-idle-neutral-01");
    assert!(!skeleton::same_bind(&cp.source, &other));
    let [(_, a), (_, b)] = groups();
    assert!(skeleton::same_bind(&a, &b));
    assert_eq!(a.key(), b.key());
    assert_eq!(a.parent.as_slice(), eo_agents::pose_pool::JOINT_PARENT.as_slice());
}

/// Trunk (pelvis to neck) and head lean of each walk, source and bake,
/// against the idle (degrees, forward positive): the plain walks look ahead
/// once the take's own head pitch is levelled (`motion::level_heads`).
#[test]
fn plain_walks_look_ahead() {
    let Some(cp) = copies() else { return };
    let sm = Manifest::styles().unwrap();
    let cm = Manifest::clips().unwrap();
    let gs = groups();
    let (id, sk) = &gs[0];
    let female = id == "female";
    let idle = motion::load_rb_clip(&cp.clips, &cm, if female { ROLES[0].female } else { ROLES[0].male }).unwrap();
    let pitch = |v: Vec3| v.z.atan2(v.y).to_degrees();
    let (pel, neck, head) = (idx("Bip01 Pelvis"), idx("Bip01 Neck"), idx("Bip01 Head"));
    let eye = idx("Bip01 LEye");
    let bi = skeleton::bake_list_on_bind(sk, Some(&cp.source), &[BakeSrc::Clip { clip: &idle, role: &ROLES[0], frames: 101, layer: None }], None, false, false, false, false).unwrap();
    let lean = |rows: &[[f32; 4]], n: usize| -> (f32, f32) {
        let t: f32 = (0..n).map(|f| pitch(at(rows, sk, f, neck) - at(rows, sk, f, pel))).sum::<f32>() / n as f32;
        let h: f32 = (0..n).map(|f| pitch(at(rows, sk, f, eye) - at(rows, sk, f, head))).sum::<f32>() / n as f32;
        (t, h)
    };
    let (ti, hi) = lean(&bi.rows, 100);
    println!("{id} idle: trunk {ti:+.1}, head-to-eye {hi:+.1}");
    let mut cycles: Vec<motion::StyleCycle> = STYLES.iter().map(|(s, p)| motion::load_style(&cp.styles, &sm, s, *p).unwrap()).collect();
    println!("heads levelled by {:?} degrees", motion::level_heads(&mut cycles));
    for c in &cycles {
        let s = c.name.as_str();
        let si: std::collections::HashMap<&str, usize> = c.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
        let order = eo_agents::motion::topo_nodes(&c.nodes);
        let mut st = 0.0;
        let mut sh = 0.0;
        for (lr, off) in &c.frames[..32] {
            let (wp, _) = eo_agents::motion::fk(&c.nodes, &order, lr, *off);
            st += pitch(wp[si["Neck"]] - wp[si["Hips"]]);
            sh += pitch(wp[si["Head_end"]] - wp[si["Head"]]);
        }
        let b = skeleton::bake_list(sk, &[BakeSrc::Style { cycle: c }], None).unwrap();
        let (bt, bh) = lean(&b.rows, 32);
        println!("{s:<16} source trunk {:+.1} head {:+.1} | bake trunk {bt:+.1} ({:+.1} on the idle), head-to-eye {bh:+.1} ({:+.1})", st / 32.0, sh / 32.0, bt - ti, bh - hi);
        if ["Neutral", "HandsInPockets", "Proud", "Followed"].contains(&s) {
            assert!((bh - hi).abs() < 10.0 && (bt - ti).abs() < 6.0, "{s}: head {:+.1}, trunk {:+.1} degrees off the idle", bh - hi, bt - ti);
        }
    }
}

/// (`--people-motion`) Every walk and standing loop on each clip set
/// with the heads held steady (`skeleton::steady_head`): the loop's mean nod
/// within `NOD_MEAN`'s limits and every frame within `NOD_FRAME`'s; the
/// call loops keep the hand at the ear; the rest of the body is untouched.
#[test]
fn steady_heads_look_ahead() {
    let Some(cp) = copies() else { return };
    let cm = Manifest::clips().unwrap();
    let sm = Manifest::styles().unwrap();
    let all_roles: Vec<&motion::Role> = ROLES.iter().chain(motion::LOUNGE_ROLES.iter()).collect();
    let mut ids: Vec<&str> = all_roles.iter().flat_map(|r| r.clips()).collect();
    ids.sort_unstable();
    ids.dedup();
    let clips: Vec<motion::RbClip> = ids.iter().map(|id| motion::load_rb_clip(&cp.clips, &cm, id).unwrap()).collect();
    let clip = |id: &str| clips.iter().find(|c| c.id == id).unwrap();
    let mut styles: Vec<motion::StyleCycle> = STYLES.iter().filter_map(|(s, p)| motion::load_style(&cp.styles, &sm, s, *p).ok()).collect();
    motion::level_heads(&mut styles);
    let head = idx("Bip01 Head");
    let nod_at = |rows: &[[f32; 4]], f: usize| -> f32 {
        let n = JOINTS.len();
        let r = &rows[(f * n + head) * 3..(f * n + head) * 3 + 3];
        // the bind's forward (+Z) through the frame's rotation
        let fz = Vec3::new(r[0][2], r[1][2], r[2][2]).normalize();
        (-fz.y).asin().to_degrees()
    };
    for (id, sk) in &groups() {
        let female = id == "female";
        let mut srcs: Vec<BakeSrc> = styles.iter().map(|c| BakeSrc::Style { cycle: c }).collect();
        for role in &all_roles {
            srcs.push(BakeSrc::Clip { clip: clip(if female { role.female } else { role.male }), role, frames: (role.seconds * role.fps).round() as u32 + 1, layer: role.layer(female).map(|(id, _)| clip(id)) });
        }
        let plain = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, false, false, false, false).unwrap();
        let steady = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, true, false, false, false).unwrap();
        println!("== {id}");
        let mut f0 = 0;
        for (i, s) in srcs.iter().enumerate() {
            let (name, n) = match s {
                BakeSrc::Style { cycle } => (cycle.name.clone(), motion::WALK_FRAMES as usize + 1),
                BakeSrc::Clip { role, frames, .. } => (role.name.to_string(), *frames as usize),
                BakeSrc::Vehicle { .. } | BakeSrc::HoldCycle { .. } => unreachable!("this fixture builds locomotion and social clips"),
            };
            let before: Vec<f32> = (f0..f0 + n - 1).map(|f| nod_at(&plain.rows, f)).collect();
            let after: Vec<f32> = (f0..f0 + n - 1).map(|f| nod_at(&steady.rows, f)).collect();
            let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
            let span = |v: &[f32]| (v.iter().cloned().fold(f32::MAX, f32::min), v.iter().cloned().fold(f32::MIN, f32::max));
            let (b0, b1) = span(&before);
            let (a0, a1) = span(&after);
            println!("  {name:<16} nod mean {:+6.1} ({b0:+6.1} .. {b1:+6.1})  steady {:+6.1} ({a0:+6.1} .. {a1:+6.1})  {:?}", mean(&before), mean(&after), steady.nods[i]);
            let is_lounge = matches!(s, BakeSrc::Clip { role, .. } if role.edit.is_lounge());
            if is_lounge {
                assert!(steady.nods[i].is_none(), "{id} {name}: steady_head must leave lounge poses untouched");
                for f in f0..f0 + n {
                    for k in 0..JOINTS.len() {
                        assert!((at(&plain.rows, sk, f, k) - at(&steady.rows, sk, f, k)).length() < 1e-4, "{id} {name}: {} moved under steady_head", JOINTS[k].0);
                    }
                }
                f0 += n;
                continue;
            }
            assert!(mean(&after) <= skeleton::NOD_MEAN[1] + 0.5 && mean(&after) >= -skeleton::NOD_MEAN[3] - 0.5, "{id} {name}: mean nod {}", mean(&after));
            assert!(a1 <= skeleton::NOD_FRAME[1] + 0.5 && a0 >= -skeleton::NOD_FRAME[3] - 0.5, "{id} {name}: nod {a0} .. {a1}");
            // Below the neck nothing moves.
            for f in f0..f0 + n {
                for k in 0..JOINTS.len() {
                    if ["Bip01 Neck", "Bip01 Head", "Bip01 MJaw", "Bip01 LEye", "Bip01 REye"].contains(&JOINTS[k].0) {
                        continue;
                    }
                    assert!((at(&plain.rows, sk, f, k) - at(&steady.rows, sk, f, k)).length() < 1e-4, "{id} {name}: {} moved", JOINTS[k].0);
                }
            }
            if let BakeSrc::Clip { role, .. } = s {
                if role.family == Family::Call {
                    let ear: Vec<f32> = (f0..f0 + n).map(|f| hand_to_head(&steady.rows, sk, f)).collect();
                    assert!(median(ear.clone()) < 0.12, "{id} {}: the knuckles are {:.3} m from the ear", role.name, median(ear));
                }
            }
            if let BakeSrc::Style { cycle } = s {
                if cycle.phone {
                    let ear: Vec<f32> = (f0..f0 + n).map(|f| hand_to_head(&plain.rows, sk, f)).collect();
                    println!("    phone walk: knuckles to the nearer ear, median {:.3} m", median(ear));
                }
            }
            f0 += n;
        }
    }
}

/// (`--people-gait`) Symmetric bind facing, flat-grounded foot retargeting,
/// stance foot-lock IK, natural elbow bend & contralateral arm swing on walks,
/// and genuine 100STYLE jog/run/sprint/crouch biomechanics on both clip groups.
#[test]
fn realistic_gait_biomechanics() {
    let Some(cp) = copies() else { return };
    let sm = Manifest::styles().unwrap();
    for (_, clip_id, _) in motion::GAIT_CLIPS {
        assert!(sm.file(&motion::style_clip_file(clip_id)).is_some(), "{clip_id} missing from 100style manifest");
    }
    let gs = groups();
    let (lt, rt, pel, lf, rf, ltoe, rtoe) = (
        idx("Bip01 L Thigh"), idx("Bip01 R Thigh"), idx("Bip01 Pelvis"),
        idx("Bip01 L Foot"), idx("Bip01 R Foot"), idx("Bip01 L Toe0"), idx("Bip01 R Toe0"),
    );
    // 1. Bind skeleton must face +Z symmetrically (0 deg pelvis yaw instead of -14.3 deg).
    for (id, sk) in &gs {
        let lat = sk.pos[lt] - sk.pos[rt];
        let yaw_deg = (-lat.z).atan2(lat.x).to_degrees();
        let ltoe_yaw = (sk.pos[ltoe].x - sk.pos[lf].x).atan2(sk.pos[ltoe].z - sk.pos[lf].z).to_degrees();
        let rtoe_yaw = (sk.pos[rtoe].x - sk.pos[rf].x).atan2(sk.pos[rtoe].z - sk.pos[rf].z).to_degrees();
        println!("symmetric bind {id}: pelvis yaw {yaw_deg:+.2} deg, toe-out L {ltoe_yaw:+.1} / R {rtoe_yaw:+.1} deg");
        assert!(yaw_deg.abs() < 0.5, "{id}: pelvis yaw {yaw_deg}");
        assert!((ltoe_yaw + rtoe_yaw).abs() < 1.5, "{id}: asymmetric toe-out L {ltoe_yaw} R {rtoe_yaw}");
    }
    // 2. Load all walk + extra gait cycles with clean heading.
    let mut cycles: Vec<motion::StyleCycle> = STYLES
        .iter()
        .map(|(s, p)| motion::load_style_clip(&cp.styles, &sm, s, &format!("{s}_FW"), *p, motion::GaitKind::Walk, true).unwrap())
        .collect();
    let mut run_cycle = None;
    for (name, clip_id, kind) in motion::GAIT_CLIPS {
        let c = motion::load_style_clip(&cp.styles, &sm, name, clip_id, false, kind, true).unwrap();
        if kind == motion::GaitKind::Run {
            run_cycle = Some(c.clone());
        }
        cycles.push(c);
    }
    cycles.push(motion::derive_sprint_cycle(&run_cycle.unwrap()));
    motion::level_heads(&mut cycles);

    for (id, sk) in &gs {
        let srcs: Vec<BakeSrc> = cycles.iter().map(|c| BakeSrc::Style { cycle: c }).collect();
        let bk = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, true, false, true, false).unwrap();
        println!("== realistic_gait {id}");
        let n = motion::WALK_FRAMES as usize;
        for (i, c) in cycles.iter().enumerate() {
            let f0 = i * (n + 1);
            let (stride, slide) = bk.strides[i].unwrap_or_else(|| panic!("{id} {}: no planted foot", c.name));
            // Pelvis heading yaw across cycle
            let mean_yaw = (0..n)
                .map(|k| {
                    let lat = at(&bk.rows, sk, f0 + k, lt) - at(&bk.rows, sk, f0 + k, rt);
                    (-lat.z).atan2(lat.x).to_degrees()
                })
                .sum::<f32>()
                / n as f32;
            // Elbow bend min/max & arm swing arc
            let bends: Vec<f32> = (0..n).map(|k| elbow_bend(&bk.rows, sk, f0 + k, "L")).collect();
            let (eb_min, eb_max) = (bends.iter().cloned().fold(f32::MAX, f32::min), bends.iter().cloned().fold(0.0, f32::max));
            let arm_z: Vec<f32> = (0..n).map(|k| {
                let d = at(&bk.rows, sk, f0 + k, idx("Bip01 L Forearm")) - at(&bk.rows, sk, f0 + k, idx("Bip01 L UpperArm"));
                d.z.atan2(-d.y).to_degrees()
            }).collect();
            let arm_arc = arm_z.iter().cloned().fold(f32::MIN, f32::max) - arm_z.iter().cloned().fold(f32::MAX, f32::min);
            // Aerial float fraction (both feet > 2.5 cm above bind ground)
            let float_frames = (0..n)
                .filter(|&k| {
                    let hl = (at(&bk.rows, sk, f0 + k, lf).y - sk.pos[lf].y).min(at(&bk.rows, sk, f0 + k, ltoe).y - sk.pos[ltoe].y);
                    let hr = (at(&bk.rows, sk, f0 + k, rf).y - sk.pos[rf].y).min(at(&bk.rows, sk, f0 + k, rtoe).y - sk.pos[rtoe].y);
                    hl > 0.025 && hr > 0.025
                })
                .count();
            let pel_drop = sk.pos[pel].y - (0..n).map(|k| at(&bk.rows, sk, f0 + k, pel).y).sum::<f32>() / n as f32;
            println!(
                "  {:<15} {:?} stride {stride:.3}m nat {:.2}m/s slide {:4.1}% yaw {:+5.1}deg elbow {:4.1}..{:5.1}deg arm_arc {:4.1}deg float {:2}/{} pel_drop {:+.3}m",
                c.name, c.kind, stride / c.seconds, slide * 100.0, mean_yaw, eb_min, eb_max, arm_arc, float_frames, n, pel_drop
            );
            if !matches!(c.name.as_str(), "CrowdAvoidance" | "Followed") {
                assert!(mean_yaw.abs() < 3.0, "{id} {}: pelvis yaw {mean_yaw}", c.name);
            }
            assert!(slide < 0.12, "{id} {}: planted-foot slide {:.1}% too high", c.name, slide * 100.0);
            if c.name == "Neutral" {
                assert!(eb_min >= 12.0 && eb_max >= 28.0, "{id} Neutral elbows too stiff: {eb_min:.1}..{eb_max:.1}");
                assert!(arm_arc >= 22.0, "{id} Neutral arm swing arc too small: {arm_arc:.1}");
            }
            if c.kind == motion::GaitKind::Run || c.kind == motion::GaitKind::Sprint {
                assert!(eb_max >= 80.0, "{id} {} elbows not bent for running: {eb_max:.1}", c.name);
                assert!(stride > 2.0, "{id} {} running stride too short: {stride:.2}", c.name);
                assert!(float_frames >= 2, "{id} {} has no aerial flight phase", c.name);
            }
            if c.kind == motion::GaitKind::Crouch {
                assert!(pel_drop > 0.14, "{id} Crouched pelvis did not drop: {pel_drop:.3}");
            }
        }
    }
}

/// (`--npc-life`) Curled finger grips on phone walks (`OnPhoneLeft`, `OnPhoneRight`)
/// and standing phone clips (`Family::Call`, `Family::Text`) wrap the fingers around
/// the handset while keeping palm frames and ear clearance intact.
#[test]
fn phone_grip_curls_fingers_and_keeps_ear_clearance() {
    let Some(cp) = copies() else { return };
    let cm = Manifest::clips().unwrap();
    let sm = Manifest::styles().unwrap();
    let styles: Vec<motion::StyleCycle> = [("OnPhoneLeft", true), ("OnPhoneRight", true)]
        .into_iter()
        .map(|(s, p)| motion::load_style(&cp.styles, &sm, s, p).unwrap())
        .collect();
    let phone_roles: Vec<&motion::Role> = ROLES.iter().filter(|r| matches!(r.family, Family::Call | Family::Text)).collect();
    let groups = groups();

    let finger_bend = |rows: &[[f32; 4]], sk: &BipSkeleton, f: usize, side: &str, finger: &str| -> f32 {
        let h = at(rows, sk, f, idx(&format!("Bip01 {side} Hand")));
        let a0 = at(rows, sk, f, idx(&format!("Bip01 {side} Finger{finger}")));
        let a1 = at(rows, sk, f, idx(&format!("Bip01 {side} Finger{finger}1")));
        let a2 = at(rows, sk, f, idx(&format!("Bip01 {side} Finger{finger}2")));
        (a0 - h).normalize().angle_between((a2 - a1).normalize()).to_degrees()
    };

    for (id, sk) in &groups {
        let female = id == "female";
        let loaded_clips: Vec<motion::RbClip> = phone_roles
            .iter()
            .map(|r| motion::load_rb_clip(&cp.clips, &cm, if female { r.female } else { r.male }).unwrap())
            .collect();
        let mut srcs: Vec<BakeSrc> = styles.iter().map(|c| BakeSrc::Style { cycle: c }).collect();
        let mut counts: Vec<usize> = vec![motion::WALK_FRAMES as usize + 1; styles.len()];
        for (r, c) in phone_roles.iter().zip(&loaded_clips) {
            let n = (r.seconds * r.fps).round() as u32 + 1;
            srcs.push(BakeSrc::Clip { clip: c, role: r, frames: n, layer: None });
            counts.push(n as usize);
        }
        let plain = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, false, false, false, false).unwrap();
        let gripped = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, false, true, false, false).unwrap();

        let mut f0 = 0usize;
        for (src, &n) in srcs.iter().zip(&counts) {
            match src {
                BakeSrc::Vehicle { .. } | BakeSrc::HoldCycle { .. } => unreachable!("this fixture only builds phone and walk clips"),
                BakeSrc::Style { cycle } => {
                    let side = if cycle.name == "OnPhoneLeft" { "L" } else { "R" };
                    let b0 = median((f0..f0 + n - 1).map(|f| finger_bend(&plain.rows, sk, f, side, "2")).collect());
                    let b1 = median((f0..f0 + n - 1).map(|f| finger_bend(&gripped.rows, sk, f, side, "2")).collect());
                    let ear = median((f0..f0 + n - 1).map(|f| hand_to_head(&gripped.rows, sk, f)).collect());
                    println!("{id} {:<14} mid-finger bend: {b0:5.1} -> {b1:5.1} deg (ear {ear:.3} m)", cycle.name);
                    assert!(b1 > 60.0 && b1 < 135.0 && b1 > b0 + 25.0, "{id} {}: expected natural phone-grip curl, got {b0:.1} -> {b1:.1} deg", cycle.name);
                    assert!(ear < 0.14, "{id} {}: ear clearance drifted ({ear:.3} m)", cycle.name);
                }
                BakeSrc::Clip { role, .. } => {
                    let mid_f = f0 + n / 2;
                    let lw = at(&gripped.rows, sk, mid_f, idx("Bip01 L Hand"));
                    let rw = at(&gripped.rows, sk, mid_f, idx("Bip01 R Hand"));
                    let eyes = (at(&gripped.rows, sk, mid_f, idx("Bip01 LEye")) + at(&gripped.rows, sk, mid_f, idx("Bip01 REye"))) * 0.5;
                    let side = if lw.y > rw.y + 0.10 { "L" } else { "R" };
                    let b1 = median((f0..f0 + n - 1).map(|f| finger_bend(&gripped.rows, sk, f, side, "2")).collect());
                    println!(
                        "{id} {:<14} mid-finger bend({side}): {b1:5.1} deg | L={lw:?} R={rw:?} dist={:.3}m eyes={eyes:?}",
                        role.name,
                        (lw - rw).length()
                    );
                    if role.family == Family::Call {
                        let ear = median((f0..f0 + n - 1).map(|f| hand_to_head(&gripped.rows, sk, f)).collect());
                        assert!(b1 > 60.0 && ear < 0.12, "{id} {}: bend {b1:.1} deg, ear {ear:.3} m", role.name);
                    } else if role.family == Family::Text {
                        let lf = (at(&gripped.rows, sk, mid_f, idx("Bip01 L Finger2")) - lw).normalize();
                        let rf = (at(&gripped.rows, sk, mid_f, idx("Bip01 R Finger2")) - rw).normalize();
                        let ll = (at(&gripped.rows, sk, mid_f, idx("Bip01 L Finger1")) - at(&gripped.rows, sk, mid_f, idx("Bip01 L Finger4"))).normalize();
                        let rl = (at(&gripped.rows, sk, mid_f, idx("Bip01 R Finger1")) - at(&gripped.rows, sk, mid_f, idx("Bip01 R Finger4"))).normalize();
                        let ln = (-ll.cross(lf)).normalize();
                        let rn = rl.cross(rf).normalize();
                        println!("  TEXT L: f={lf:.2?} n={ln:.2?} l={ll:.2?}");
                        println!("  TEXT R: f={rf:.2?} n={rn:.2?} l={rl:.2?}");
                        assert!(b1 > 55.0 && b1 < 130.0, "{id} text: expected cradled finger curl, got {b1:.1} deg");
                    }
                }
            }
            f0 += n;
        }
    }
}

// The actor surface is in its measured bind. Pass these exact lounge frames
// through the same palette transfer used by the renderer. The dormant
// standing slots contain two neutral frames each. Slot 3 carries two
// neutral frames and a two-frame sit marker ahead of the lounge samples.
const LOUNGE_PREFIX: usize = 10;

fn lounge_actor(
    root: &std::path::Path,
    sk: &BipSkeleton,
    female: bool,
    rows: &[[f32; 4]],
    counts: &[usize],
) -> eo_agents::library::Library {
    let mut lib = eo_agents::library::Library::default();
    lib.meta.motion.group_bind = vec![sk.pos.iter().map(|p| p.to_array()).collect()];
    lib.meta.motion.group_female = vec![female];
    lib.meta.skeletons = 1;
    lib.meta.people_groups = 1;
    lib.meta.clip_frames = [2, 2, 2, 4 + counts.iter().sum::<usize>() as u32];
    lib.meta.clip_base = [0, 2, 4, 6];
    let loops = &mut lib.meta.motion.loops[3];
    loops.push(motion::LoopMeta {
        family: Family::Sit,
        first: 2,
        frames: 1,
        seconds: 1.,
        ..Default::default()
    });
    let mut first = 4;
    for (role, &n) in motion::LOUNGE_ROLES.iter().zip(counts) {
        loops.push(motion::LoopMeta {
            family: role.family,
            first,
            frames: n as u32 - 1,
            seconds: role.seconds,
            ..Default::default()
        });
        first += n as u32;
    }
    for _ in 0..LOUNGE_PREFIX * JOINTS.len() {
        lib.bones.extend([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]);
    }
    lib.bones.extend_from_slice(rows);
    crate::hero_rig::attach_actor(lib, root)
}

/// Comprehensive verification of all 4 park-lounging families (`LieBack`, `LieSide`,
/// `LieStomach`, `SitLounge`) across both clip sets on the measured bind:
/// - exact bone-length preservation across all 55 joints & every frame
/// - realistic joint heights, ground contact, and skinned hero-mesh vertex grounding
/// - anatomical elbow/knee bends and wrist twist bounds (zero backwards joints / candy-wrapper wrists)
/// - exact loop closure (`frame[0] == frame[last]`) and smooth non-zero breathing/gaze life.
#[test]
fn lounge_poses_anatomy_grounding_and_loops() {
    let Some(cp) = copies() else { return };
    let root = crate::hero_rig::actor_pack();
    let cm = Manifest::clips().unwrap();
    let lounge_roles: Vec<&motion::Role> = motion::LOUNGE_ROLES.iter().collect();
    assert_eq!(lounge_roles.len(), 4, "expected 4 lounging roles in LOUNGE_ROLES");
    assert!(lounge_roles.iter().all(|r| r.edit.is_lounge()), "every LOUNGE_ROLES entry must use a lounge edit");
    assert!(!eo_agents::library::CookOptions::default().lounge_motions, "CookOptions::default() keeps lounge_motions off for hash parity");
    assert!(eo_agents::library::CookOptions { lounge_motions: true, ..Default::default() }.lounge_motions);

    let skin_min_max_y = |rows: &[[f32; 4]], verts: &[eo_agents::AgentVertex], frame: usize| -> (f32, f32) {
        let n = JOINTS.len();
        let mut mn = f32::MAX;
        let mut mx = f32::MIN;
        for v in verts {
            let p = Vec3::from(v.pos).extend(1.0);
            let mut y = 0.0f32;
            let mut wsum = 0.0f32;
            for i in 0..4 {
                let w = v.weights[i] as f32 / 255.0;
                if w <= 0.0 {
                    continue;
                }
                let j = v.joints[i] as usize;
                let r1 = Vec4::from(rows[(frame * n + j) * 3 + 1]);
                y += w * r1.dot(p);
                wsum += w;
            }
            if wsum > 0.01 {
                y /= wsum;
                mn = mn.min(y);
                mx = mx.max(y);
            }
        }
        (mn, mx)
    };

    let head_fwd = |rows: &[[f32; 4]], sk: &BipSkeleton, f: usize| -> Vec3 {
        let n = JOINTS.len();
        let h = idx("Bip01 Head");
        let r = &rows[(f * n + h) * 3..(f * n + h) * 3 + 3];
        let hl = sk.pos[idx("Bip01 L Thigh")] - sk.pos[idx("Bip01 R Thigh")];
        let bfwd = Vec3::new(hl.x, 0.0, hl.z).normalize().cross(Vec3::Y).normalize();
        Vec3::new(
            Vec3::new(r[0][0], r[0][1], r[0][2]).dot(bfwd),
            Vec3::new(r[1][0], r[1][1], r[1][2]).dot(bfwd),
            Vec3::new(r[2][0], r[2][1], r[2][2]).dot(bfwd),
        )
        .normalize()
    };

    // True anatomical parent for exact bone-length checking (`Finger{f}2` hangs from `Finger{f}1`
    // in `curl_finger_chain`, whereas `BipSkeleton::parent` keeps both phalanges under `Finger{f}`).
    let anatomical_parent = |sk: &BipSkeleton, k: usize| -> Option<usize> {
        let name = JOINTS[k].0;
        if name.contains("Finger") && name.ends_with('2') && name.len() >= 15 {
            let pip = format!("{}1", &name[..name.len() - 1]);
            JOINTS.iter().position(|(b, _)| *b == pip).or(sk.parent[k])
        } else {
            sk.parent[k]
        }
    };

    let knee_bend = |rows: &[[f32; 4]], sk: &BipSkeleton, f: usize, side: &str| -> f32 {
        let h = at(rows, sk, f, idx(&format!("Bip01 {side} Thigh")));
        let k = at(rows, sk, f, idx(&format!("Bip01 {side} Calf")));
        let a = at(rows, sk, f, idx(&format!("Bip01 {side} Foot")));
        (k - h).normalize().angle_between((a - k).normalize()).to_degrees()
    };

    // Approximate wrist twist: angle between relative Hand->Forearm rotation and bind relative rotation.
    let wrist_delta_deg = |rows: &[[f32; 4]], f: usize, side: &str| -> f32 {
        let n = JOINTS.len();
        let mat3_of = |j: usize| -> glam::Mat3 {
            let r = &rows[(f * n + j) * 3..(f * n + j) * 3 + 3];
            glam::Mat3::from_cols(
                Vec3::new(r[0][0], r[1][0], r[2][0]),
                Vec3::new(r[0][1], r[1][1], r[2][1]),
                Vec3::new(r[0][2], r[1][2], r[2][2]),
            )
        };
        let rf = glam::Quat::from_mat3(&mat3_of(idx(&format!("Bip01 {side} Forearm")))).normalize();
        let rh = glam::Quat::from_mat3(&mat3_of(idx(&format!("Bip01 {side} Hand")))).normalize();
        rf.angle_between(rh).to_degrees()
    };

    for (av_id, sk) in &groups() {
        let female = av_id == "female";

        let loaded: Vec<motion::RbClip> = lounge_roles
            .iter()
            .map(|r| motion::load_rb_clip(&cp.clips, &cm, if female { r.female } else { r.male }).unwrap())
            .collect();
        let mut srcs = vec![];
        let mut counts = vec![];
        for (r, c) in lounge_roles.iter().zip(&loaded) {
            let n = (r.seconds * r.fps).round() as u32 + 1;
            srcs.push(BakeSrc::Clip { clip: c, role: r, frames: n, layer: None });
            counts.push(n as usize);
        }
        let baked = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, true, false, false, false).unwrap();
        let actor = root.as_ref().map(|root| lounge_actor(root, sk, female, &baked.rows, &counts));
        let verts = actor.as_ref().map(crate::hero_rig::actor_vertices);
        println!("=== LOUNGE CHECK: {av_id} ===");

        let mut f0 = 0usize;
        for (i, (role, &n)) in lounge_roles.iter().zip(&counts).enumerate() {
            assert_eq!(baked.lifts[i], 0.0, "{av_id} {}: lounge lift must be 0", role.name);
            assert!(baked.nods[i].is_none(), "{av_id} {}: steady_head must not modify lounge pose", role.name);

            let mut max_bone_err = 0.0f32;
            let mut max_bone_pair = "";
            let mut min_joint_y = f32::MAX;
            let mut min_joint_name = "";
            let mut max_horiz_r = 0.0f32;
            let mut max_step = 0.0f32;
            let mut max_wrist_deg = 0.0f32;
            let mut min_skin_y = f32::MAX;
            let mut max_skin_y = f32::MIN;
            let mut spine2_min = Vec3::splat(f32::MAX);
            let mut spine2_max = Vec3::splat(f32::MIN);
            let mut face_dirs = Vec::with_capacity(n);
            let mut l_foot_y_span = (f32::MAX, f32::MIN);
            let mut r_foot_y_span = (f32::MAX, f32::MIN);

            for df in 0..n {
                let f = f0 + df;
                // 1. Exact bone lengths across all 55 joints.
                for k in 0..JOINTS.len() {
                    let pk = at(&baked.rows, sk, f, k);
                    if pk.y < min_joint_y {
                        min_joint_y = pk.y;
                        min_joint_name = JOINTS[k].0;
                    }
                    max_horiz_r = max_horiz_r.max(pk.x.hypot(pk.z));
                    if let Some(par) = anatomical_parent(sk, k) {
                        let l0 = (sk.pos[k] - sk.pos[par]).length();
                        let l1 = (pk - at(&baked.rows, sk, f, par)).length();
                        let err = (l1 - l0).abs();
                        if err > max_bone_err {
                            max_bone_err = err;
                            max_bone_pair = JOINTS[k].0;
                        }
                    }
                }
                if df + 1 < n {
                    let step = (0..JOINTS.len()).map(|k| (at(&baked.rows, sk, f + 1, k) - at(&baked.rows, sk, f, k)).length()).fold(0.0f32, f32::max);
                    max_step = max_step.max(step);
                }
                // Sample mesh vertex grounding on key frames (0, 25%, 50%, 75%)
                if let Some(verts) = verts.filter(|_| df == 0 || df == n / 4 || df == n / 2 || df == (3 * n) / 4) {
                    let lib = actor.as_ref().unwrap();
                    let model = &lib.models[lib.meta.player_model as usize];
                    let first = (model.skeleton as usize + LOUNGE_PREFIX * JOINTS.len()) * 3;
                    let (sy0, sy1) = skin_min_max_y(&lib.bones[first..], verts, f);
                    min_skin_y = min_skin_y.min(sy0);
                    max_skin_y = max_skin_y.max(sy1);
                }

                // Limb bend & wrist sanity
                for side in ["L", "R"] {
                    let eb = elbow_bend(&baked.rows, sk, f, side);
                    let kb = knee_bend(&baked.rows, sk, f, side);
                    assert!((6.0..150.0).contains(&eb), "{av_id} {} f={df} {side} elbow bend {eb:.1} deg", role.name);
                    assert!((4.0..145.0).contains(&kb), "{av_id} {} f={df} {side} knee bend {kb:.1} deg", role.name);
                    max_wrist_deg = max_wrist_deg.max(wrist_delta_deg(&baked.rows, f, side));
                }

                let s2 = at(&baked.rows, sk, f, idx("Bip01 Spine2"));
                spine2_min = spine2_min.min(s2);
                spine2_max = spine2_max.max(s2);
                face_dirs.push(head_fwd(&baked.rows, sk, f));
                let lfy = at(&baked.rows, sk, f, idx("Bip01 L Foot")).y;
                let rfy = at(&baked.rows, sk, f, idx("Bip01 R Foot")).y;
                l_foot_y_span = (l_foot_y_span.0.min(lfy), l_foot_y_span.1.max(lfy));
                r_foot_y_span = (r_foot_y_span.0.min(rfy), r_foot_y_span.1.max(rfy));
            }

            let seam_err = (0..JOINTS.len()).map(|k| (at(&baked.rows, sk, f0, k) - at(&baked.rows, sk, f0 + n - 1, k)).length()).fold(0.0f32, f32::max);
            let breath_disp = (spine2_max - spine2_min).length();
            let mut gaze_sweep_deg = 0.0f32;
            for a in &face_dirs {
                for b in &face_dirs {
                    gaze_sweep_deg = gaze_sweep_deg.max(a.angle_between(*b).to_degrees());
                }
            }

            // Mid-frame key landmark positions for readable diagnostics & pose assertions
            let mf = f0 + n / 2;
            let pel = at(&baked.rows, sk, mf, idx("Bip01 Pelvis"));
            let s2 = at(&baked.rows, sk, mf, idx("Bip01 Spine2"));
            let hd = at(&baked.rows, sk, mf, idx("Bip01 Head"));
            let lsh = at(&baked.rows, sk, mf, idx("Bip01 L UpperArm"));
            let rsh = at(&baked.rows, sk, mf, idx("Bip01 R UpperArm"));
            let le = at(&baked.rows, sk, mf, idx("Bip01 L Forearm"));
            let re = at(&baked.rows, sk, mf, idx("Bip01 R Forearm"));
            let lh = at(&baked.rows, sk, mf, idx("Bip01 L Hand"));
            let rh = at(&baked.rows, sk, mf, idx("Bip01 R Hand"));
            let lk = at(&baked.rows, sk, mf, idx("Bip01 L Calf"));
            let rk = at(&baked.rows, sk, mf, idx("Bip01 R Calf"));
            let lf = at(&baked.rows, sk, mf, idx("Bip01 L Foot"));
            let rf = at(&baked.rows, sk, mf, idx("Bip01 R Foot"));
            let lt = at(&baked.rows, sk, mf, idx("Bip01 L Toe0"));
            let fwd = head_fwd(&baked.rows, sk, mf);
            let eb_l = elbow_bend(&baked.rows, sk, mf, "L");
            let eb_r = elbow_bend(&baked.rows, sk, mf, "R");

            println!(
                "  {:<12} bone_err={:.4}m({max_bone_pair}) min_j_y={:+.3}({min_joint_name}) skin_y=[{:+.3},{:+.3}] r_xz={:.2}m seam={:.5}m step={:.4}m wrist_max={:.1}deg breath={:.4}m gaze={:.1}deg eb=({:.0},{:.0})",
                role.name, max_bone_err, min_joint_y, min_skin_y, max_skin_y, max_horiz_r, seam_err, max_step, max_wrist_deg, breath_disp, gaze_sweep_deg, eb_l, eb_r
            );
            println!(
                "               pel=({:+.2},{:+.2},{:+.2}) s2.y={:.2} hd=({:+.2},{:+.2},{:+.2}) fwd=({:+.2},{:+.2},{:+.2}) lsh.y={:.2} rsh.y={:.2} le.y={:.2} re.y={:.2} lh=({:+.2},{:+.2},{:+.2}) rh=({:+.2},{:+.2},{:+.2}) lk.y={:.2} rk.y={:.2} lf.y={:.2} rf.y={:.2}",
                pel.x, pel.y, pel.z, s2.y, hd.x, hd.y, hd.z, fwd.x, fwd.y, fwd.z, lsh.y, rsh.y, le.y, re.y, lh.x, lh.y, lh.z, rh.x, rh.y, rh.z, lk.y, rk.y, lf.y, rf.y
            );

            assert!(max_bone_err < 1e-3, "{av_id} {}: bone length drift {max_bone_err}", role.name);
            assert!(min_joint_y >= -0.02, "{av_id} {}: joint sunk below ground ({min_joint_y:.3} m)", role.name);
            if verts.is_some() {
                assert!(min_skin_y >= -0.045 && min_skin_y <= 0.035, "{av_id} {}: skin ground contact out of range ({min_skin_y:+.3} m)", role.name);
            }
            assert!(seam_err < 1e-4, "{av_id} {}: loop not closed ({seam_err:.5} m)", role.name);
            assert!(max_step < 0.05, "{av_id} {}: jittery step ({max_step:.4} m)", role.name);
            assert!(max_wrist_deg < 105.0, "{av_id} {}: excessive wrist twist ({max_wrist_deg:.1} deg)", role.name);
            assert!(breath_disp > 0.004, "{av_id} {}: chest breathing too small ({breath_disp:.4} m)", role.name);
            assert!(gaze_sweep_deg > 6.0, "{av_id} {}: head gaze motion too small ({gaze_sweep_deg:.1} deg)", role.name);

            match role.family {
                Family::LieBack => {
                    assert!((0.10..0.16).contains(&pel.y), "{av_id} lie-back pelvis y={:.3}", pel.y);
                    assert!(s2.y < 0.165, "{av_id} lie-back upper back hovering like ab-crunch (s2.y={:.3})", s2.y);
                    assert!((0.11..0.22).contains(&hd.y) && hd.z < pel.z - 0.45, "{av_id} lie-back head {hd:?}");
                    assert!(fwd.y > 0.80, "{av_id} lie-back should gaze skyward, fwd={fwd:?}");
                    assert!((lh - hd).length() < 0.24 && (rh - hd).length() < 0.24, "{av_id} lie-back hands behind head");
                    assert!((0.04..0.10).contains(&le.y) && (0.04..0.10).contains(&re.y), "{av_id} lie-back elbows should rest near blanket ({:.2}, {:.2})", le.y, re.y);
                    assert!(lk.y > 0.30 && lt.y < 0.04, "{av_id} lie-back left knee bent up & foot planted");
                    assert!(rk.y < 0.17 && rf.y < 0.095 && rf.z > pel.z + 0.55, "{av_id} lie-back right leg should rest heavy on ground (rk.y={:.2}, rf.y={:.2})", rk.y, rf.y);
                }
                Family::LieSide => {
                    assert!((0.11..0.17).contains(&pel.y), "{av_id} lie-side pelvis y={:.3}", pel.y);
                    assert!((0.40..0.72).contains(&hd.y) && hd.x < pel.x - 0.35, "{av_id} lie-side head {hd:?}");
                    assert!(fwd.z > 0.70, "{av_id} lie-side face should gaze +Z, fwd={fwd:?}");
                    assert!((0.04..0.085).contains(&re.y) && (0.03..0.075).contains(&rh.y), "{av_id} lie-side right elbow/hand planted ({:.3}, {:.3})", re.y, rh.y);
                    assert!((70.0..125.0).contains(&eb_r), "{av_id} lie-side supporting right elbow must bend ~90 deg, not lock straight ({eb_r:.1} deg)");
                    assert!((re.x - rsh.x).abs() < 0.18, "{av_id} lie-side right elbow too far behind shoulder ({:.2} vs {:.2})", re.x, rsh.x);
                    assert!(le.y <= lsh.y + 0.02, "{av_id} lie-side free left elbow must not poke up like chicken wing (le.y={:.2} vs lsh.y={:.2})", le.y, lsh.y);
                    assert!((lk - rk).length() > 0.12 && rk.y < 0.14 && lk.y < 0.24, "{av_id} lie-side legs staggered & grounded (lk.y={:.2}, rk.y={:.2})", lk.y, rk.y);
                }
                Family::LieStomach => {
                    assert!((0.10..0.17).contains(&pel.y), "{av_id} lie-stomach pelvis y={:.3}", pel.y);
                    assert!((0.32..0.60).contains(&hd.y) && hd.z > pel.z + 0.35, "{av_id} lie-stomach head {hd:?}");
                    assert!(fwd.z > 0.70, "{av_id} lie-stomach face should gaze +Z, fwd={fwd:?}");
                    assert!((0.04..0.085).contains(&le.y) && (0.04..0.085).contains(&re.y), "{av_id} lie-stomach elbows planted ({:.3}, {:.3})", le.y, re.y);
                    assert!((0.04..0.075).contains(&lh.y) && (0.04..0.075).contains(&rh.y), "{av_id} lie-stomach hands cleanly above ground ({:.3}, {:.3})", lh.y, rh.y);
                    assert!((le.y - lh.y).abs() < 0.025 && (re.y - rh.y).abs() < 0.025, "{av_id} lie-stomach forearms must lie parallel to ground (le={:.3}, lh={:.3})", le.y, lh.y);
                    assert!((0.05..0.13).contains(&lk.y) && (0.05..0.13).contains(&rk.y), "{av_id} lie-stomach knees grounded ({:.3}, {:.3})", lk.y, rk.y);
                    assert!(lf.y > 0.25 && rf.y > 0.25, "{av_id} lie-stomach calves raised ({:.3}, {:.3})", lf.y, rf.y);
                    assert!((l_foot_y_span.1 - l_foot_y_span.0) > 0.06 && (r_foot_y_span.1 - r_foot_y_span.0) > 0.06, "{av_id} lie-stomach lazy calf bob");
                }
                Family::SitLounge => {
                    assert!((0.09..0.16).contains(&pel.y), "{av_id} sit-lounge pelvis y={:.3}", pel.y);
                    assert!((0.52..0.85).contains(&hd.y), "{av_id} sit-lounge head y={:.3}", hd.y);
                    assert!(fwd.z > 0.70, "{av_id} sit-lounge face should gaze +Z, fwd={fwd:?}");
                    assert!((0.02..0.07).contains(&lh.y) && (0.02..0.07).contains(&rh.y), "{av_id} sit-lounge palms planted ({:.3}, {:.3})", lh.y, rh.y);
                    assert!(eb_l >= 28.0 && eb_r >= 28.0, "{av_id} sit-lounge elbows should stay softly bent ({eb_l:.1}, {eb_r:.1} deg)");
                    assert!(lh.z < pel.z - 0.18 && rh.z < pel.z - 0.18, "{av_id} sit-lounge hands behind hips ({:.2}, {:.2})", lh.z, rh.z);
                    assert!(lk.y > 0.30 && lt.y < 0.04, "{av_id} sit-lounge left knee bent up & foot planted");
                    assert!(rf.z > pel.z + 0.55, "{av_id} sit-lounge right leg stretched forward");
                }
                _ => unreachable!(),
            }

            f0 += n;
        }
    }
}

/// Measure the hanging arm angle of each standing loop and, when the actor pack is present, the gap to the clothed hip.
#[test]
fn hanging_arms_hang_plumb() {
    let Some(cp) = copies() else { return };
    let cm = Manifest::clips().unwrap();
    let actor = actor_mesh();
    let roles = motion::roles(true);
    let mut ids: Vec<&str> = roles.iter().flat_map(|r| r.clips()).collect();
    ids.sort_unstable();
    ids.dedup();
    let clips: Vec<motion::RbClip> = ids.iter().map(|id| motion::load_rb_clip(&cp.clips, &cm, id).unwrap()).collect();
    let clip = |id: &str| clips.iter().find(|c| c.id == id).unwrap();
    let (pelvis, lh, lu, le, lt, rt) = (idx("Bip01 Pelvis"), idx("Bip01 L Hand"), idx("Bip01 L UpperArm"), idx("Bip01 L Forearm"), idx("Bip01 L Thigh"), idx("Bip01 R Thigh"));
    let hand_set: Vec<usize> = (0..JOINTS.len()).filter(|&k| JOINTS[k].0.starts_with("Bip01 L Hand") || JOINTS[k].0.starts_with("Bip01 L Finger")).collect();
    let trunk = |k: usize| {
        let n = JOINTS[k].0;
        n == "Bip01 Pelvis" || n.starts_with("Bip01 Spine") || n.ends_with("Thigh")
    };
    let mut measured = 0;
    for (id, sk) in &groups() {
        let female = id == "female";
        let srcs: Vec<BakeSrc> = roles
            .iter()
            .filter(|r| matches!(r.family, Family::Idle | Family::Wait))
            .map(|r| BakeSrc::Clip { clip: clip(if female { r.female } else { r.male }), role: r, frames: (r.seconds * r.fps).round() as u32 + 1, layer: None })
            .collect();
        let b = skeleton::bake_list_on_bind(sk, Some(&cp.source), &srcs, None, false, false, false, false).unwrap();
        let mut f0 = 0;
        for s in &srcs {
            let BakeSrc::Clip { role, frames, .. } = s else { unreachable!() };
            let n = *frames as usize;
            let range = f0..f0 + n;
            f0 += n;
            let rows = &b.rows;
            let hanging: Vec<usize> = range.filter(|&f| at(rows, sk, f, lh).y - at(rows, sk, f, pelvis).y < 0.04).collect();
            if hanging.len() < n / 2 {
                println!("  {:<11} the left hand is up in {} of {n} frames: not a hanging stance", role.name, n - hanging.len());
                continue;
            }
            let lat_at = |f: usize| (at(rows, sk, f, lt) - at(rows, sk, f, rt)).normalize();
            let tilt = |f: usize, k: usize| {
                let d = at(rows, sk, f, k) - at(rows, sk, f, lu);
                d.dot(lat_at(f)).atan2(-d.y).to_degrees()
            };
            let upper = median(hanging.iter().map(|&f| tilt(f, le)).collect());
            let whole = median(hanging.iter().map(|&f| tilt(f, lh)).collect());
            // the skin gap at the median hanging frame
            let f = hanging[hanging.len() / 2];
            let lat = lat_at(f);
            let pv = at(rows, sk, f, pelvis);
            let skin = |v: &eo_agents::AgentVertex| {
                let p = Vec3::from(v.pos).extend(1.0);
                let mut o = Vec3::ZERO;
                for k in 0..4 {
                    let w = v.weights[k] as f32 / 255.0;
                    if w > 0.0 {
                        let j = v.joints[k] as usize;
                        let r = &rows[(f * JOINTS.len() + j) * 3..(f * JOINTS.len() + j) * 3 + 3];
                        o += w * Vec3::new(Vec4::from(r[0]).dot(p), Vec4::from(r[1]).dot(p), Vec4::from(r[2]).dot(p));
                    }
                }
                o
            };
            let dominant = |v: &eo_agents::AgentVertex| v.joints[(0..4).max_by_key(|&k| v.weights[k]).unwrap()] as usize;
            if let Some(lib) = &actor {
                let body = crate::hero_rig::actor_vertices(lib);
                let hand: Vec<Vec3> = body.iter().filter(|v| hand_set.contains(&dominant(v))).map(skin).collect();
                assert!(!hand.is_empty());
                let (lo, hi) = hand.iter().fold((f32::MAX, f32::MIN), |(a, c), p| (a.min(p.y), c.max(p.y)));
                let hand_in = hand.iter().map(|p| (*p - pv).dot(lat)).fold(f32::MAX, f32::min);
                let hip_out = body.iter().filter(|v| trunk(dominant(v))).map(skin).filter(|p| p.y >= lo && p.y <= hi).map(|p| (p - pv).dot(lat)).fold(0.0, f32::max);
                let gap = hand_in - hip_out;
                println!("  {:<11} upper arm {upper:+5.1} deg off plumb, whole arm {whole:+5.1} deg, hand to the trunk's skin {gap:+.3} m", role.name);
            }
            measured += 1;
            // a guard against a bake that throws the arms out (a T or an A at bind
            // leaking through), not a quality bound: the takes measure 0-12 deg.
            assert!(upper.abs() < 20.0 && whole.abs() < 20.0, "{} {}: the arm is held out ({upper:.1} / {whole:.1} deg)", id, role.name);
        }
    }
    assert!(measured > 0);
}

// ------------------------------------------------------------------ (`--npc-live-motion`) CPU Biomechanical Rollout Tests

#[cfg(test)]
mod npc_live_motion_suite {
    use eo_agents::feed::{FeedContext, FeedHeroConfig, Feeder, Ground, LiveCitizenSpeechCue};
    use eo_agents::gait;
    use eo_agents::library::Library;
    use eo_agents::morphs::{
        AK_BROW_DOWN_L, AK_BROW_INNER_UP, AK_BROW_OUTER_UP_L, AK_BROW_OUTER_UP_R,
        AK_CHEEK_SQUINT_L, AK_EYE_SQUINT_L, AK_EYE_WIDE_L, AK_EYE_WIDE_R, AK_JAW_OPEN,
        AK_MOUTH_CLOSE, AK_MOUTH_FUNNEL, AK_MOUTH_PUCKER, AK_MOUTH_STRETCH_L,
        AK_MOUTH_STRETCH_R, AK_NOSE_SNEER_L, FacialController, FacialInput, SpeechVisemeInput,
        SpeechVisemeTimeline, VI_AA, VI_FF, VI_O, VI_PP, VI_SIL,
    };
    use eo_agents::npc_live_motion::{
        self, ActionChoreography, LiveMotionInput, LiveMotionState, NpcPoseTelemetry,
        audit_pose_frames, canonical_bip_bind, conversational_gesture_profile, is_pose_finite,
        synthesize_locomotion_base_pose,
    };
    use eo_agents::pose_pool::{
        J_HEAD, J_L_FARM, J_L_HAND, J_L_UARM, J_PELVIS, J_R_HAND, J_R_THIGH, J_SPINE2,
        LIVE_POSE_JOINTS, LiveHeroRequest, LivePosePool, action_choreography_from_behavior,
    };
    use eo_agents::{CLASS_PERSON, CLIP_IDLE, CLIP_PHONE, GpuAgent, GpuMesh, GpuModel, HERO_MORPH_WEIGHTS, LODS};
    use eo_sim::output::{
        AgentBuffer, AgentInstance, HeldPropKind, KIND_WALKER_BASE, NpcActionCue, NpcBehaviorCue,
        NpcReactionKind, NpcRichState, SocialState,
    };
    use eo_sim::world::Frame;
    use glam::{Quat, Vec3};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    static TOGGLE_LOCK: Mutex<()> = Mutex::new(());

    struct LiveMotionGuard;
    impl LiveMotionGuard {
        fn set(on: bool) -> Self {
            npc_live_motion::set_enabled(on);
            Self
        }
    }
    impl Drop for LiveMotionGuard {
        fn drop(&mut self) {
            npc_live_motion::set_enabled(false);
        }
    }

    /// Drive the real controller through walk, jog, full run, braking and a
    /// turn at rest. Read the two weighted shoe surfaces after live skinning.
    /// Telemetry cannot detect a frame that skipped the solver entirely.
    #[test]
    fn fitted_shoes_follow_the_sampled_gait_through_speed_changes() {
        use eo_agents::{PortraitHair, feed::player_body_loco, locomotion::LocomotionState};
        use eo_agents::pose_pool::{J_L_FOOT, J_R_FOOT};
        use glam::Vec4;
        let Some(root) = std::env::var_os("EO_METAHUMAN_STUDIES").map(std::path::PathBuf::from) else {
            eprintln!("skipping optional paired source solves");
            return;
        };
        let roots = eo_agents::motion::MotionRoots::from_env();
        if roots.clips.is_none() || roots.styles.is_none() {
            eprintln!("skipping optional packed motion data");
            return;
        }
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(true);
        for name in ["female", "male"] {
            let pack = root.join(name);
            let lib = Library::motion_only_packed(42).unwrap().with_styled_portrait(
                &pack.join("actor"), Some(&pack.join("fit")), true, PortraitHair::Source,
            ).unwrap();
            let cast = lib.meta.metahuman_actor.as_ref().unwrap();
            let model = cast.models[0];
            let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
            let mut indices = lib.indices[mesh.first_index as usize..][..mesh.index_count as usize].to_vec();
            indices.sort_unstable();
            indices.dedup();
            let soles = [J_L_FOOT, J_R_FOOT].map(|foot| {
                let mut points = Vec::new();
                for &index in &indices {
                    let v = lib.vertices[mesh.base_vertex as usize + index as usize];
                    if eo_agents::vertex_role(v.tag) != eo_agents::M_ROLE_CLOTH {
                        continue;
                    }
                    let weight = |joint: usize| v.joints.into_iter().zip(v.weights)
                        .filter(|&(j, _)| j as usize == joint)
                        .map(|(_, w)| u32::from(w)).sum::<u32>();
                    if weight(foot) + weight(foot + 1) == 255 {
                        points.push((Vec3::from(v.pos).extend(1.), weight(foot + 1) as f32 / 255.));
                    }
                }
                assert!(points.len() > 100);
                points
            });
            for (hz, grade) in [(30, 0.), (60, 0.042)] {
                let dt = 1. / hz as f64;
                let ground = |x: f64, z: f64| grade * (z + 0.2 * x);
                let mut gait = LocomotionState::default();
                let mut pool = LivePosePool::new(1);
                let mut pos = [0.; 3];
                let mut last = [None; 2];
                let mut support = [0; 2];
                let mut flight = 0;
                for i in 0..11 * hz {
                    let time = i as f64 * dt;
                    let ramp = |a: f64, b: f64| ((time - a) / (b - a)).clamp(0., 1.);
                    let speed = 1.30 * (ramp(0.5, 1.4) - ramp(7.2, 8.1))
                        + 2.30 * (ramp(2.8, 3.8) - ramp(5.3, 6.3));
                    let yaw = 0.85 * ramp(1.7, 2.55) - 0.6 * ramp(4.25, 5.1) + 1.4 * ramp(8.5, 9.8);
                    pos[0] += yaw.sin() * speed * dt;
                    pos[2] += yaw.cos() * speed * dt;
                    pos[1] = ground(pos[0], pos[2]);
                    let mut agent = player_body_loco(&lib, &mut gait, pos, yaw, speed, false, false, time, dt).unwrap();
                    agent.model = model;
                    agent.scale = lib.meta.model_scale(model) as f32;
                    let request = LiveHeroRequest {
                        citizen_key: 42, agent_index: 0, agent: &agent, rich: None, region_origin: [0.; 2],
                        dist_to_cam: 1.14, seated_wheel_local: None, seated_steer_rad: 0.,
                        ev100: 14., cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO,
                        emit_strands: false, pose_override: None,
                    };
                    let (out, _) = pool.evaluate(&lib, &[request], time, ground);
                    let actor = &out.instances[0];
                    let origin = Vec3::from_slice(&actor.pos_scale);
                    let rotation = Quat::from_array(actor.rot);
                    let mut low = f32::INFINITY;
                    for (side, joint) in [J_L_FOOT, J_R_FOOT].into_iter().enumerate() {
                        let at = |i: usize| {
                            let (p, w) = soles[side][i];
                            let bone = |j: usize| Vec3::from_array(std::array::from_fn(|a|
                                Vec4::from(out.live_bones[3 * j + a]).dot(p)));
                            let q = bone(joint).lerp(bone(joint + 1), w);
                            origin + rotation * (q * actor.pos_scale[3])
                        };
                        let (index, gap) = (0..soles[side].len()).map(|i| {
                            let p = at(i);
                            (i, p.y - ground(p.x.into(), p.z.into()) as f32)
                        }).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                        assert!(gap >= -0.00015, "{name} {hz} Hz frame {i} penetration {gap}");
                        low = low.min(gap);
                        if gap < 0.00015 {
                            if let Some((prior, anchor)) = last[side] {
                                // Compare the very same vertex across a heel-to-toe roll.
                                let drift: Vec3 = at(prior) - anchor;
                                assert!(drift.x.hypot(drift.z) < 0.001, "{name} {hz} Hz frame {i} drift {drift:?}");
                                support[side] += 1;
                            }
                            last[side] = Some((index, at(index)));
                        } else {
                            last[side] = None;
                        }
                    }
                    if speed < 0.1 {
                        assert!(low < 0.00025, "{name} {hz} Hz frame {i} unsupported turn {low}");
                    } else if speed > 3.5 && low > 0.005 {
                        flight += 1;
                    }
                }
                assert!(flight > hz / 4);
                assert!(support.iter().all(|n| *n > hz));
            }
        }
    }

    fn print_and_assert_audit(name: &str, frames: &[NpcPoseTelemetry]) -> eo_agents::npc_live_motion::BiomechAudit {
        let audit = audit_pose_frames(frames);
        println!(
            "npc_live_motion [{name:<24}] n={:3} slide={:.3}cm (p95={:.3}cm) ground={:.3}cm bone={:.4}mm vel={:.1}deg/s hyper={} breath=[{:.2}..{:.2}]mm inert={} pass={}",
            audit.frame_count,
            audit.max_foot_slide_cm,
            audit.p95_foot_slide_cm,
            audit.max_ground_err_cm,
            audit.max_bone_drift_mm,
            audit.max_joint_vel_deg_s,
            audit.hyper_ext_count,
            audit.breath_lift_min_mm,
            audit.breath_lift_max_mm,
            audit.inertialization_count,
            audit.passed,
        );
        assert!(
            audit.passed,
            "npc_live_motion [{name}] failed biomechanical audit: {:?}",
            audit.failure_summary()
        );
        audit
    }

    /// 1. Straight 60 Hz walk across a sloped SF sidewalk (4.0 s = 240 frames).
    #[test]
    fn npc_live_motion_straight_walk_audit() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(101);
        let rich = NpcRichState::default();
        let dt = 1.0f32 / 60.0;
        let speed = 1.38f32;
        let slope = 0.14f32; // 14% SF hill rising along +Z
        let ground = |_x: f64, z: f64| z * slope as f64;

        let mut phase = 0.0f64;
        let mut z = 0.0f32;
        let mut frames = Vec::with_capacity(240);
        for step in 0..240 {
            let t = step as f64 * dt as f64;
            let y = ground(0.0, z as f64) as f32;
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, slope, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 101,
                world_pos: Vec3::new(0.0, y, z),
                world_rot: Quat::IDENTITY,
                scale: 1.0,
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (_pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, ground);
            frames.push(tel);
            z += speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        let audit = print_and_assert_audit("straight_walk_hill", &frames);
        assert!(frames.iter().any(|f| f.l_contact) && frames.iter().any(|f| f.r_contact), "both feet plant cleanly");
        assert!(audit.breath_lift_span_mm > 1.5, "visible continuous breathing chest lift: {:.2} mm", audit.breath_lift_span_mm);
    }

    /// 2. Sudden 180-degree startled turn (walk forward -> sudden threat behind -> 180 deg pivot & retreat).
    #[test]
    fn npc_live_motion_sudden_180_startled_turn() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(202);
        let dt = 1.0f32 / 60.0;
        let mut phase = 0.0f64;
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0f32;
        let mut frames = Vec::with_capacity(240);

        for step in 0..240 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            let (speed, state_key) = if step < 60 {
                (1.35f32, 1u64)
            } else if step < 96 {
                // Rapid 180 deg turn over 0.60 s with high startle impulse.
                let u = (step - 60) as f32 / 36.0;
                yaw = std::f32::consts::PI * (u * u * (3.0 - 2.0 * u));
                rich.behavior.reaction = NpcReactionKind::ConfrontOrFlee;
                rich.behavior.startle = (1.0 - u * 0.7).clamp(0.0, 1.0);
                rich.behavior.tension = 0.85;
                rich.behavior.exertion = 0.75;
                rich.behavior.alert_target = [pos.x, 1.62, pos.z - 2.5];
                rich.behavior.alert_weight = 1.0;
                (0.45 * (1.0 - u) + 0.15, 2u64)
            } else {
                yaw = std::f32::consts::PI;
                let u = ((step - 96) as f32 / 40.0).min(1.0);
                rich.behavior.reaction = NpcReactionKind::ConfrontOrFlee;
                rich.behavior.startle = (0.3 * (1.0 - u)).max(0.0);
                rich.behavior.tension = 0.75;
                rich.behavior.exertion = 0.85;
                rich.behavior.glance_back = 0.80;
                (1.2 + 1.4 * u, 3u64)
            };
            let rot = Quat::from_rotation_y(yaw);
            let fwd = rot * Vec3::Z;
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, rich.behavior.reaction, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 202,
                world_pos: pos,
                world_rot: rot,
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                state_key,
                rich: Some(&rich),
                ..Default::default()
            };
            let (_pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            frames.push(tel);
            pos += fwd * (speed * dt);
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        let audit = print_and_assert_audit("sudden_180_startled", &frames);
        assert!(audit.inertialization_count >= 2, "inertializer must fire on reaction/state switches");
        assert!(frames.iter().any(|f| f.startle_recoil > 0.35), "startle recoil spring activated");
    }

    /// 3. Sprint-stop curb halt (4.4 m/s sprint braking to 0.0 m/s right onto a 15 cm SF curb edge).
    #[test]
    fn npc_live_motion_sprint_stop_curb_halt() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(303);
        let dt = 1.0f32 / 60.0;
        // Sidewalk curb at z >= 5.2 m rises 0.15 m above street asphalt (0.0 m).
        let ground = |_x: f64, z: f64| if z >= 5.2 { 0.15 } else { 0.0 };

        let mut phase = 0.0f64;
        let mut z = 0.0f32;
        let mut speed = 4.4f32;
        let mut frames = Vec::with_capacity(210);

        for step in 0..210 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            if step >= 60 && step < 115 {
                let u = (step - 60) as f32 / 55.0;
                speed = 4.4 * (1.0 - u).powf(1.2);
            } else if step >= 115 {
                speed = 0.0;
            }
            // Populate predicted future_offsets_xz reflecting braking deceleration.
            let mut fut = [[0.0f32; 2]; 3];
            for (hi, &h) in [0.20f32, 0.40, 0.60].iter().enumerate() {
                let decel = if step >= 50 && step < 115 { 6.5 } else { 0.0 };
                let v_end = (speed - decel * h).max(0.0);
                let dz = 0.5 * (speed + v_end) * h;
                fut[hi] = [0.0, dz];
            }
            rich.behavior.future_offsets_xz = fut;
            rich.behavior.exertion = (speed / 4.4).clamp(0.15, 1.0);
            let y = ground(0.0, z as f64) as f32;
            let state_key = if speed > 0.25 { 1 } else { 2 };
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 303,
                world_pos: Vec3::new(0.0, y, z),
                world_rot: Quat::IDENTITY,
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                state_key,
                rich: Some(&rich),
                ..Default::default()
            };
            let (_pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, ground);
            frames.push(tel);
            z += speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        let audit = print_and_assert_audit("sprint_stop_curb", &frames);
        let peak_hz = frames.iter().map(|f| f.breath_hz).fold(0.0f32, f32::max);
        assert!(peak_hz > 0.50, "sprint exertion escalates breathing rate: {peak_hz:.3} Hz");
        assert!(audit.max_ground_err_cm <= 1.5);
    }

    /// 4. Rain hunch + protective forearm shield while hurrying down a wet street.
    #[test]
    fn npc_live_motion_rain_hunch_and_shield() {
        let bind = canonical_bip_bind();
        let mut state_clear = LiveMotionState::new(404);
        let mut state_rain = LiveMotionState::new(404);
        let dt = 1.0f32 / 60.0;
        let speed = 1.65f32;
        let mut phase = 0.0f64;
        let mut z = 0.0f32;
        let mut frames = Vec::with_capacity(180);
        let mut last_clear = None;
        let mut last_rain = None;

        for step in 0..180 {
            let t = step as f64 * dt as f64;
            let rich_clear = NpcRichState::default();
            let mut rich_rain = NpcRichState::default();
            if step >= 30 {
                rich_rain.behavior.reaction = NpcReactionKind::RainShelter;
                rich_rain.behavior.posture_hunch = 0.88;
                rich_rain.behavior.tension = 0.45;
                rich_rain.behavior.exertion = 0.40;
            }
            let base_c = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, NpcReactionKind::None, &rich_clear, t as f32);
            let base_r = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, rich_rain.behavior.reaction, &rich_rain, t as f32);
            let inp_c = LiveMotionInput {
                citizen_key: 404,
                world_pos: Vec3::new(0.0, 0.0, z),
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                rich: Some(&rich_clear),
                ..Default::default()
            };
            let inp_r = LiveMotionInput {
                state_key: if step >= 30 { 2 } else { 1 },
                rich: Some(&rich_rain),
                ..inp_c
            };
            let (pc, _) = npc_live_motion::step_npc_pose(&mut state_clear, &base_c, &bind, &inp_c, |_, _| 0.0);
            let (pr, tel) = npc_live_motion::step_npc_pose(&mut state_rain, &base_r, &bind, &inp_r, |_, _| 0.0);
            frames.push(tel);
            last_clear = Some(pc);
            last_rain = Some(pr);
            z += speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        print_and_assert_audit("rain_hunch_shield", &frames);
        let pc = last_clear.unwrap();
        let pr = last_rain.unwrap();
        // Rain posture hunches head/spine forward and raises right hand to shield brow/collar.
        assert!(
            pr.pos[J_HEAD].z > pc.pos[J_HEAD].z + 0.04,
            "rain hunch pushes head/spine forward: clear={:.3} rain={:.3}",
            pc.pos[J_HEAD].z,
            pr.pos[J_HEAD].z
        );
        assert!(
            pr.pos[J_R_HAND].y > pr.pos[J_SPINE2].y + 0.05 && pr.pos[J_R_HAND].y > pc.pos[J_R_HAND].y + 0.35,
            "rain shield raises right forearm near collar/brow: clear={:.3} rain={:.3} chest={:.3}",
            pc.pos[J_R_HAND].y,
            pr.pos[J_R_HAND].y,
            pr.pos[J_SPINE2].y
        );
    }

    /// 5. Phone-filming while walking (`PauseInspectOrFilm` composes cleanly over walking legs).
    #[test]
    fn npc_live_motion_phone_filming_while_walking() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(505);
        let dt = 1.0f32 / 60.0;
        let speed = 1.05f32;
        let mut phase = 0.0f64;
        let mut z = 0.0f32;
        let mut frames = Vec::with_capacity(180);
        let mut last_pose = None;

        for step in 0..180 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            rich.held_prop = HeldPropKind::Phone;
            rich.behavior.reaction = NpcReactionKind::PauseInspectOrFilm;
            rich.behavior.alert_target = [2.5, 1.55, z + 3.0];
            rich.behavior.alert_weight = 0.90;
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, rich.behavior.reaction, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 505,
                world_pos: Vec3::new(0.0, 0.0, z),
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            frames.push(tel);
            last_pose = Some(pose);
            z += speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        print_and_assert_audit("phone_film_walking", &frames);
        let p = last_pose.unwrap();
        assert!(
            p.pos[J_R_HAND].y > p.pos[J_SPINE2].y && p.pos[J_R_HAND].z > p.pos[J_SPINE2].z + 0.18,
            "filming right hand held up ahead of chest/eyes: hand={:?} spine2={:?}",
            p.pos[J_R_HAND],
            p.pos[J_SPINE2]
        );
        assert!(frames.iter().any(|f| f.l_contact) && frames.iter().any(|f| f.r_contact));
    }

    /// 6. Bump flinch + recoil + anticipatory sidestep dodge + gesture transitions.
    #[test]
    fn npc_live_motion_bump_flinch_recoil_and_sidestep() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(606);
        let dt = 1.0f32 / 60.0;
        let mut phase = 0.0f64;
        let mut pos = Vec3::ZERO;
        let mut frames = Vec::with_capacity(240);
        let mut peak_hand_raise = 0.0f32;
        let mut max_right_shift = 0.0f32;

        for step in 0..240 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            let (speed, state_key) = if step < 60 {
                // Anticipatory wary sidestep right (+1.0 -> -X in body frame).
                rich.behavior.reaction = NpcReactionKind::WarySidestep;
                rich.behavior.sidestep_bias = 0.90;
                rich.behavior.tension = 0.65;
                rich.behavior.alert_target = [1.2, 1.62, pos.z + 2.0];
                rich.behavior.alert_weight = 0.9;
                (1.15f32, 1u64)
            } else if step < 120 {
                // Sudden physical bump -> sharp startle impulse decaying over 1.0 s + VerbalSnap!
                let u = (step - 60) as f32 / 60.0;
                rich.behavior.reaction = NpcReactionKind::VerbalSnap;
                rich.behavior.startle = (1.0 - u * 1.4).max(0.0);
                rich.behavior.tension = 0.90;
                rich.behavior.exertion = 0.70;
                rich.behavior.alert_target = [0.4, 1.62, pos.z + 1.2];
                rich.behavior.alert_weight = 1.0;
                (0.25 * (1.0 - u), 2u64)
            } else if step < 180 {
                // Recovery -> WarmGreet & BriefNod transition test.
                rich.behavior.reaction = if step < 150 {
                    NpcReactionKind::WarmGreet
                } else {
                    NpcReactionKind::BriefNod
                };
                rich.behavior.tension = 0.15;
                (0.0, if step < 150 { 3 } else { 4 })
            } else {
                // Resuming walk with glance-back vigilance.
                rich.behavior.reaction = NpcReactionKind::None;
                rich.behavior.glance_back = 0.85;
                rich.behavior.alert_target = [-0.5, 1.62, pos.z - 3.0];
                rich.behavior.alert_weight = 0.65;
                (1.25, 5u64)
            };
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, rich.behavior.reaction, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 606,
                world_pos: pos,
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                state_key,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            if step < 60 {
                max_right_shift = max_right_shift.max(-pose.pos[J_PELVIS].x);
            }
            if (60..90).contains(&step) {
                peak_hand_raise = peak_hand_raise.max(pose.pos[J_L_HAND].y.max(pose.pos[J_R_HAND].y));
            }
            frames.push(tel);
            pos.z += speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        print_and_assert_audit("bump_flinch_sidestep", &frames);
        assert!(max_right_shift > 0.03, "sidestep right shifts pelvis toward -X: {max_right_shift:.3} m");
        assert!(peak_hand_raise > 1.15, "bump flinch raises hands defensively: {peak_hand_raise:.3} m");
        let max_glance = frames[180..].iter().map(|f| f.head_yaw_deg.abs()).fold(0.0f32, f32::max);
        assert!(max_glance > 25.0, "glance_back triggers over-the-shoulder head turn: {max_glance:.1} deg");
    }

    /// 7. Strict Eyes -> Head -> Shoulders anticipation lag-order verification (both left & right targets).
    #[test]
    fn npc_live_motion_eyes_head_shoulders_lag_order() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;
        for &(side_label, tx) in &[("left_50deg", 3.5f32), ("right_50deg", -3.5f32)] {
            let mut state = LiveMotionState::new(707);
            let mut rich = NpcRichState::default();
            rich.behavior.alert_target = [tx, 1.62, 3.0];
            rich.behavior.alert_weight = 1.0;

            let mut frames = Vec::with_capacity(150);
            for step in 0..150 {
                let t = step as f64 * dt as f64;
                let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
                let inp = LiveMotionInput {
                    citizen_key: 707,
                    time: t,
                    dt,
                    rich: Some(&rich),
                    ..Default::default()
                };
                let (_pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
                frames.push(tel);
            }
            print_and_assert_audit(side_label, &frames);
            let sign = tx.signum();
            let last = frames.last().unwrap();
            let target_eye = (last.eye_yaw_deg * sign) * 0.5;
            let target_head = (last.head_yaw_deg * sign) * 0.5;
            let target_sh = (last.shoulder_yaw_deg * sign) * 0.5;
            let t_eye = frames.iter().find(|f| f.eye_yaw_deg * sign >= target_eye).unwrap().time_s;
            let t_head = frames.iter().find(|f| f.head_yaw_deg * sign >= target_head).unwrap().time_s;
            let t_sh = frames.iter().find(|f| f.shoulder_yaw_deg * sign >= target_sh).unwrap().time_s;
            println!("  lag order [{side_label}]: t_eye={t_eye:.3}s < t_head={t_head:.3}s < t_shoulder={t_sh:.3}s (steady eye={:.1} head={:.1} sh={:.1} deg)", last.eye_yaw_deg, last.head_yaw_deg, last.shoulder_yaw_deg);
            assert!(
                t_eye < t_head && t_head < t_sh,
                "{side_label}: expected t_eye ({t_eye:.3}s) < t_head ({t_head:.3}s) < t_shoulder ({t_sh:.3}s)"
            );
        }
    }

    /// 8. Exact off-parity when `npc_live_motion::set_enabled(false)` AND live-motion activation
    ///    when `set_enabled(true)` across both `LivePosePool` and `FacialController` (zero external/ assets).
    #[test]
    fn npc_live_motion_off_parity_and_pool_facial_integration() {
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(false);
        assert!(!npc_live_motion::enabled());

        // The pose and facial controllers only require the joint table and buffer spans.
        let bind = canonical_bip_bind();
        let mut lib = Library::default();
        lib.vertices.resize(8, eo_agents::AgentVertex::default());
        lib.indices = vec![0, 1, 2, 2, 3, 0];
        lib.meshes.push(GpuMesh {
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            pad: [0, LIVE_POSE_JOINTS as u32, 0],
            ..Default::default()
        });
        lib.models.push(GpuModel {
            meshes: [0; LODS],
            class: CLASS_PERSON,
            joints: LIVE_POSE_JOINTS as u32,
            radius: 1.0,
            ..Default::default()
        });
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);
        lib.meta.motion.group_bind.push(bind.to_vec());
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_seconds = [1.0; 4];
        for _ in 0..LIVE_POSE_JOINTS {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }

        let agent = GpuAgent {
            pos: [0.0, 0.0, 0.0],
            model: 0,
            rot: [0.0, 0.0, 0.0, 1.0],
            speed: 1.2,
            scale: 1.0,
            anim: 0.25,
            ..Default::default()
        };
        let rich_plain = NpcRichState { citizen_id: 901, ..Default::default() };
        let rich_cued = NpcRichState {
            citizen_id: 901,
            behavior: NpcBehaviorCue {
                reaction: NpcReactionKind::RainShelter,
                exertion: 0.85,
                posture_hunch: 0.90,
                tension: 0.80,
                startle: 0.90,
                glance_back: 0.70,
                sidestep_bias: 0.75,
                alert_target: [3.0, 1.62, 3.0],
                alert_weight: 1.0,
                future_offsets_xz: [[0.1, 0.25], [0.2, 0.5], [0.3, 0.75]],
                is_speaking: true,
                speaking_emphasis: 0.85,
                listening_nod: 0.65,
                conversation_partner_pos: [1.5, 1.62, 2.0],
                rain_wetness: 0.85,
                sweat_exertion: 0.75,
                ..Default::default()
            },
            ..Default::default()
        };

        // OFF-PARITY CHECK: with live_motion OFF, rich_plain vs rich_cued must produce BIT-EXACT
        // LivePosePool output and BIT-EXACT FacialController output!
        let mut pool_a = LivePosePool::new(8);
        let mut pool_b = LivePosePool::new(8);
        let req_a = LiveHeroRequest {
            citizen_key: 901,
            agent_index: 0,
            agent: &agent,
            rich: Some(&rich_plain),
            region_origin: [0.0, 0.0],
            dist_to_cam: 4.0,
            seated_wheel_local: None,
            seated_steer_rad: 0.0,
            ev100: 12.0,
            cold_fog: 0.0,
            rain_wetness: 0.0,
            wind_world: Vec3::ZERO,
            emit_strands: false,
            pose_override: None,
        };
        let req_b = LiveHeroRequest { rich: Some(&rich_cued), ..req_a };
        let (out_a, _) = pool_a.evaluate(&lib, &[req_a], 1.0, |_, _| 0.0);
        let (out_b, _) = pool_b.evaluate(&lib, &[req_b], 1.0, |_, _| 0.0);
        assert_eq!(out_a.live_bones, out_b.live_bones, "OFF parity: live_bones must be bit-exact");
        assert_eq!(out_a.morph_weights, out_b.morph_weights, "OFF parity: morph_weights must be bit-exact");
        assert_eq!(out_a.instances, out_b.instances, "OFF parity: HeroInstanceData must be bit-exact");
        assert!(pool_b.last_live_motion_telemetry(901).is_none());

        let mut fc_off_a = FacialController::default();
        let mut fc_off_b = FacialController::default();
        let fa = fc_off_a.step(&FacialInput::from_rich(&rich_plain, 1.0, 1.0 / 60.0, None, 12.0, 0.0));
        let fb = fc_off_b.step(&FacialInput::from_rich(&rich_cued, 1.0, 1.0 / 60.0, None, 12.0, 0.0));
        assert_eq!(fa.weights, fb.weights, "OFF parity: FacialController weights must be bit-exact");

        // ON CHECK: enabling `--npc-live-motion` activates pose + facial coupling cleanly.
        npc_live_motion::set_enabled(true);
        let mut pool_on = LivePosePool::new(8);
        let mut tels = Vec::new();
        for step in 0..30 {
            let t = 1.0 + step as f64 * (1.0 / 60.0);
            let _ = pool_on.evaluate(&lib, &[req_b], t, |_, _| 0.0);
            if let Some(tel) = pool_on.last_live_motion_telemetry(901) {
                tels.push(tel);
            }
        }
        assert_eq!(tels.len(), 30);
        print_and_assert_audit("live_pose_pool_on", &tels);

        let mut fc_on = FacialController::default();
        let mut f_in = FacialInput::from_rich(&rich_cued, 1.0, 1.0 / 60.0, None, 12.0, 0.0);
        f_in.breath_inhale = 1.0;
        let out_on = fc_on.step(&f_in);
        assert!(out_on.weights[AK_EYE_WIDE_L] > fb.weights[AK_EYE_WIDE_L] + 0.40, "startle widens eyes");
        assert!(out_on.weights[AK_BROW_DOWN_L] > fb.weights[AK_BROW_DOWN_L] + 0.20, "tension knits brows");
        assert!(out_on.weights[AK_JAW_OPEN] > fb.weights[AK_JAW_OPEN] + 0.20, "exertion/startle parts jaw");
        assert!(out_on.weights[AK_NOSE_SNEER_L] > fb.weights[AK_NOSE_SNEER_L] + 0.08, "exertion flares nostrils");
    }

    /// 9. Round 2 Regression (a): 1-frame umbrella equip without state_key change must auto-inertialize,
    ///    stay `<= 750 deg/s`, stage deploy smoothly over 0.35 s, and raise grip clear above head!
    #[test]
    fn npc_live_motion_umbrella_equip_staged_and_clear_of_head() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(910);
        let dt = 1.0f32 / 60.0;
        let speed = 1.25f32;
        let mut phase = 0.0f64;
        let mut z = 0.0f32;
        let mut frames = Vec::with_capacity(180);
        let mut hand_before = 0.0f32;
        let mut hand_mid = 0.0f32;
        let mut hand_after = 0.0f32;
        let mut head_after = 0.0f32;

        for step in 0..180 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            if step >= 60 {
                // Instantaneous prop equip with SAME state_key!
                rich.held_prop = HeldPropKind::Umbrella;
            }
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 910,
                world_pos: Vec3::new(0.0, 0.0, z),
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                state_key: 1, // Deliberately unchanged to verify automatic prop/pose-jump inertialization!
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose), "step={step}: non-finite pose");
            if step == 59 {
                hand_before = pose.pos[J_R_HAND].y;
            } else if step == 70 {
                hand_mid = pose.pos[J_R_HAND].y;
            } else if step == 120 {
                hand_after = pose.pos[J_R_HAND].y;
                head_after = pose.pos[J_HEAD].y;
            }
            frames.push(tel);
            z += speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        let audit = print_and_assert_audit("umbrella_equip_1frame", &frames);
        assert!(audit.inertialization_count >= 1, "umbrella equip must auto-trigger inertializer");
        assert!(audit.max_joint_vel_deg_s <= 750.0, "vel {:.1} > 750 deg/s", audit.max_joint_vel_deg_s);
        assert!(
            hand_mid > hand_before + 0.15 && hand_mid < hand_after - 0.10,
            "umbrella deploy should ramp smoothly over 0.35 s: before={hand_before:.3} mid={hand_mid:.3} after={hand_after:.3}"
        );
        assert!(
            hand_after >= head_after + 0.05,
            "elevated umbrella grip must clear head height: hand={hand_after:.3} head={head_after:.3}"
        );
    }

    /// 10. Round 2 Regression (b): 5.5% slope tailing vigilance + pre-cut over-the-shoulder glances +
    ///     rapid 180-deg turn + grocery-bag thigh clearance + continuous stance + zero shoulder flare!
    #[test]
    fn npc_live_motion_180_turn_tailing_glance_bag_and_shoulder_clean() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(920);
        let dt = 1.0f32 / 60.0;
        let slope = 0.055f32;
        let ground = |_x: f64, z: f64| z * slope as f64;
        let mut phase = 0.0f64;
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0f32;
        let mut frames = Vec::with_capacity(300);

        let mut pre_cut_max_head = 0.0f32;
        let mut pre_cut_max_eye = 0.0f32;
        let mut pre_cut_max_sh = 0.0f32;
        let mut max_eye_head_split = 0.0f32;
        let mut max_head_sh_split = 0.0f32;
        let mut max_sh_abs = 0.0f32;
        let mut max_l_arm_out_deg = 0.0f32;
        let mut min_bag_thigh_gap = f32::MAX;

        for step in 0..300 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            rich.held_prop = HeldPropKind::GroceryBag;
            let speed = if step < 180 {
                // Tailed while walking uphill on 5.5% slope!
                rich.behavior.reaction = NpcReactionKind::WarySidestep;
                rich.behavior.glance_back = 0.90;
                rich.behavior.tension = 0.70;
                rich.behavior.alert_target = [pos.x - 0.35, 1.62, pos.z - 2.4];
                rich.behavior.alert_weight = 0.95;
                1.20f32
            } else if step < 210 {
                // Sharp 180-deg cut-off turn over 0.50 s!
                let u = (step - 180) as f32 / 30.0;
                yaw = std::f32::consts::PI * (u * u * (3.0 - 2.0 * u));
                rich.behavior.reaction = NpcReactionKind::CrossStreetAvoid;
                rich.behavior.tension = 0.85;
                rich.behavior.startle = (0.75 * (1.0 - u)).max(0.0);
                rich.behavior.alert_target = [pos.x + 0.25, 1.62, pos.z + 1.1];
                rich.behavior.alert_weight = 1.0;
                0.75 * (1.0 - 0.5 * u)
            } else {
                yaw = std::f32::consts::PI;
                rich.behavior.reaction = NpcReactionKind::WarySidestep;
                rich.behavior.tension = 0.55;
                rich.behavior.glance_back = 0.65;
                1.25f32
            };
            let rot = Quat::from_rotation_y(yaw);
            let fwd = rot * Vec3::Z;
            pos.y = ground(pos.x as f64, pos.z as f64) as f32;
            let base = synthesize_locomotion_base_pose(&bind, speed, phase as f32, slope * fwd.z, rich.behavior.reaction, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 920,
                world_pos: pos,
                world_rot: rot,
                speed,
                gait_phase: phase as f32,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, ground);
            assert!(is_pose_finite(&pose), "step={step}: non-finite pose");
            assert!(
                tel.l_contact || tel.r_contact,
                "step={step} (t={t:.2}s): double-unplanted mid-turn gap! l_c={} r_c={}",
                tel.l_contact,
                tel.r_contact
            );

            let eh = (tel.eye_yaw_deg - tel.head_yaw_deg).abs();
            let hs = (tel.head_yaw_deg - tel.shoulder_yaw_deg).abs();
            max_eye_head_split = max_eye_head_split.max(eh);
            max_head_sh_split = max_head_sh_split.max(hs);
            max_sh_abs = max_sh_abs.max(tel.shoulder_yaw_deg.abs());
            if step < 180 {
                pre_cut_max_head = pre_cut_max_head.max(tel.head_yaw_deg.abs());
                pre_cut_max_eye = pre_cut_max_eye.max(tel.eye_yaw_deg.abs());
                pre_cut_max_sh = pre_cut_max_sh.max(tel.shoulder_yaw_deg.abs());
            }

            // Left upper-arm outward abduction (+X vs -Y) must stay well under stiff 35-deg flare.
            let lu = (pose.pos[J_L_FARM] - pose.pos[J_L_UARM]).normalize();
            let l_out_deg = lu.x.max(0.0).atan2((-lu.y).max(0.1)).to_degrees();
            max_l_arm_out_deg = max_l_arm_out_deg.max(l_out_deg);

            // Grocery bag right hand stays cleanly outward from right thigh (zero thigh clip!).
            let bag_gap = pose.pos[J_R_THIGH].x - pose.pos[J_R_HAND].x;
            min_bag_thigh_gap = min_bag_thigh_gap.min(bag_gap);

            frames.push(tel);
            pos.x += fwd.x * speed * dt;
            pos.z += fwd.z * speed * dt;
            phase = gait::advance_phase(phase, speed as f64, dt as f64, 1.72);
        }
        let audit = print_and_assert_audit("s5_180_tailing_bag", &frames);
        println!(
            "  S5 checks: pre_cut(eye={pre_cut_max_eye:.1}, head={pre_cut_max_head:.1}, sh={pre_cut_max_sh:.1} deg) max_splits(e-h={max_eye_head_split:.1}<=34, h-s={max_head_sh_split:.1}<=68, sh={max_sh_abs:.1}<=28) l_arm_out={max_l_arm_out_deg:.1}deg bag_gap={min_bag_thigh_gap:.3}m"
        );
        assert!(audit.max_joint_vel_deg_s <= 750.0, "vel {:.1} > 750 deg/s", audit.max_joint_vel_deg_s);
        assert!(max_eye_head_split <= 34.1, "impossible eye-vs-head split: {max_eye_head_split:.2} deg");
        assert!(max_head_sh_split <= 68.1, "head-vs-shoulder exceeded 68 deg: {max_head_sh_split:.2} deg");
        assert!(max_sh_abs <= 28.1, "shoulder exceeded 28 deg: {max_sh_abs:.2} deg");
        assert!(pre_cut_max_head > 55.0 && pre_cut_max_eye > 80.0 && pre_cut_max_sh > 15.0, "missing pre-cut shoulder-check glance!");
        assert!(max_l_arm_out_deg < 24.0, "left shoulder flared outward: {max_l_arm_out_deg:.1} deg");
        assert!(min_bag_thigh_gap >= 0.19, "grocery bag clipped near right thigh: gap={min_bag_thigh_gap:.3} m");
    }

    /// 11. Round 2 Regression (c): NaN / Inf / zero-length `alert_target` & corrupted base pose stress test.
    #[test]
    fn npc_live_motion_nan_and_zero_target_stress_stays_finite() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(930);
        let dt = 1.0f32 / 60.0;
        let mut frames = Vec::with_capacity(90);

        for step in 0..90 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            let mut base = synthesize_locomotion_base_pose(&bind, 1.1, (t as f32 * 0.9) % 1.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let rot = match step % 6 {
                0 => {
                    // Exact zero-length relative vector at eye height!
                    rich.behavior.reaction = NpcReactionKind::IgnoreRushed;
                    rich.behavior.alert_target = [0.0, 1.63, 0.085];
                    rich.behavior.alert_weight = 1.0;
                    Quat::IDENTITY
                }
                1 => {
                    // Partial NaN alert_target + NaN weight!
                    rich.behavior.reaction = NpcReactionKind::CrossStreetAvoid;
                    rich.behavior.alert_target = [f32::NAN, 1.62, 2.0];
                    rich.behavior.alert_weight = f32::NAN;
                    rich.behavior.posture_hunch = f32::NAN;
                    rich.behavior.sidestep_bias = f32::INFINITY;
                    Quat::IDENTITY
                }
                2 => {
                    // Infinite look_at & antipodal quaternion!
                    rich.look_at = [f32::INFINITY, f32::NEG_INFINITY, 0.0];
                    rich.look_at_weight = f32::INFINITY;
                    rich.behavior.future_offsets_xz = [[f32::NAN, 0.2], [f32::INFINITY, 0.4], [0.0, f32::NEG_INFINITY]];
                    Quat::from_xyzw(0.0, 0.0, 0.0, 0.0) // degenerate zero quat!
                }
                3 => {
                    // Corrupted incoming base_pose head quaternion!
                    base.dq[J_HEAD] = Quat::from_xyzw(f32::NAN, 0.0, 0.0, f32::NAN);
                    base.pos[J_HEAD] = Vec3::splat(f32::NAN);
                    rich.behavior.reaction = NpcReactionKind::IgnoreRushed;
                    Quat::from_rotation_y(std::f32::consts::PI)
                }
                4 => {
                    rich.behavior.reaction = NpcReactionKind::WarySidestep;
                    rich.behavior.alert_target = [1.5, 1.62, 1.5];
                    rich.behavior.alert_weight = 0.85;
                    Quat::from_rotation_y(0.4)
                }
                _ => {
                    rich.behavior.reaction = NpcReactionKind::None;
                    rich.behavior.alert_target = [f32::NAN; 3];
                    rich.behavior.alert_weight = 0.0;
                    Quat::IDENTITY
                }
            };
            let inp = LiveMotionInput {
                citizen_key: 930,
                world_pos: Vec3::new(0.0, 0.0, step as f32 * 0.015),
                world_rot: rot,
                speed: 0.9,
                gait_phase: (t as f32 * 0.9) % 1.0,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose), "step={step}: pose became non-finite under stress!");
            assert!(tel.l_foot_world.iter().all(|v| v.is_finite()));
            assert!(tel.r_foot_world.iter().all(|v| v.is_finite()));
            assert!(tel.eye_yaw_deg.is_finite() && tel.head_yaw_deg.is_finite() && tel.shoulder_yaw_deg.is_finite());
            assert!((tel.eye_yaw_deg - tel.head_yaw_deg).abs() <= 34.1);
            frames.push(tel);
        }
        let audit = audit_pose_frames(&frames);
        println!(
            "npc_live_motion [nan_zero_stress         ] n={:3} bone={:.4}mm vel={:.1}deg/s hyper={} inert={}",
            audit.frame_count, audit.max_bone_drift_mm, audit.max_joint_vel_deg_s, audit.hyper_ext_count, audit.inertialization_count
        );
        // Under deliberate 180-deg root quaternion teleports + NaN/Inf corruption, bone lengths,
        // hyper-extension, finiteness, and joint angular velocity caps must all still hold strictly!
        assert!(audit.max_bone_drift_mm <= 1.0);
        assert_eq!(audit.hyper_ext_count, 0);
        assert!(audit.max_joint_vel_deg_s <= 750.0);
    }

    /// 12. Round 2 Regression (d): Animated `VerbalSnap` & `ConfrontThief` never freeze statically,
    ///     and `RainShelter` performs brief rain-onset sky-glance before hunching.
    #[test]
    fn npc_live_motion_animated_gestures_never_freeze() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;

        // VerbalSnap continuous rhythmic gesture check.
        let mut st_snap = LiveMotionState::new(941);
        let mut rich_snap = NpcRichState::default();
        rich_snap.behavior.reaction = NpcReactionKind::VerbalSnap;
        rich_snap.behavior.tension = 0.85;
        let mut r_hand_min = Vec3::splat(f32::MAX);
        let mut r_hand_max = Vec3::splat(f32::MIN);
        let mut snap_frames = Vec::new();
        for step in 0..120 {
            let t = step as f64 * dt as f64;
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, rich_snap.behavior.reaction, &rich_snap, t as f32);
            let inp = LiveMotionInput { citizen_key: 941, time: t, dt, rich: Some(&rich_snap), ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_snap, &base, &bind, &inp, |_, _| 0.0);
            if step >= 30 {
                r_hand_min = r_hand_min.min(pose.pos[J_R_HAND]);
                r_hand_max = r_hand_max.max(pose.pos[J_R_HAND]);
            }
            snap_frames.push(tel);
        }
        print_and_assert_audit("verbal_snap_animated", &snap_frames);
        let snap_span = (r_hand_max - r_hand_min).length();
        assert!(snap_span > 0.08, "VerbalSnap arm froze statically: hand span={snap_span:.3} m");

        // ConfrontThief vs PanicFlee differentiation.
        let mut st_conf = LiveMotionState::new(942);
        let mut rich_conf = NpcRichState::default();
        rich_conf.social_state = SocialState::ConfrontThief;
        rich_conf.behavior.reaction = NpcReactionKind::ConfrontOrFlee;
        let mut c_min = Vec3::splat(f32::MAX);
        let mut c_max = Vec3::splat(f32::MIN);
        let mut conf_frames = Vec::new();
        for step in 0..120 {
            let t = step as f64 * dt as f64;
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, rich_conf.behavior.reaction, &rich_conf, t as f32);
            let inp = LiveMotionInput { citizen_key: 942, time: t, dt, rich: Some(&rich_conf), ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_conf, &base, &bind, &inp, |_, _| 0.0);
            if step >= 30 {
                c_min = c_min.min(pose.pos[J_R_HAND]);
                c_max = c_max.max(pose.pos[J_R_HAND]);
            }
            conf_frames.push(tel);
        }
        print_and_assert_audit("confront_animated", &conf_frames);
        assert!((c_max - c_min).length() > 0.06, "ConfrontThief pointing gesture should animate cleanly");
    }

    /// 13. Audio-synchronized 15-viseme co-articulation (anticipation, crisp bilabial VI_PP closure,
    ///     rounded O/U funnel/pucker, stress-peak brow/cheek coupling, and living conversation eyes/blinks).
    #[test]
    fn npc_live_motion_lip_sync_coarticulation_and_conversation_eyes() {
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(true);

        let tl = SpeechVisemeTimeline::from_text(
            "Oh mama, pay for coffee before the fog!",
            0.95,
            0.0,
            0.38,
            0.20,
        );
        // 40–70 ms anticipatory co-articulation precedes phoneme onset at t = 0.
        let lead = tl.sample(-0.032);
        assert!(
            lead.visemes[VI_O] > 0.15 && lead.lip_round > 0.15,
            "expected anticipatory co-articulation before t=0: {lead:?}"
        );

        let mut fc = FacialController::default();
        let dt = 1.0f32 / 60.0;
        let mut peaks = [0.0f32; 15];
        let mut max_close = 0.0f32;
        let mut max_funnel = 0.0f32;
        let mut max_pucker = 0.0f32;
        let mut max_brow_up = 0.0f32;
        let mut max_cheek = 0.0f32;
        let mut min_jaw_on_pp = 1.0f32;
        let mut max_jaw_on_aa = 0.0f32;
        let mut onset_blink = false;
        let mut turn_blink = false;
        let mut max_aversion = 0.0f32;

        for step in 0..340 {
            let t = step as f64 * dt as f64;
            let sv = if step < 15 {
                SpeechVisemeInput::default()
            } else {
                tl.sample(((step - 15) as f32 * dt) % (tl.duration_s() + 0.12))
            };
            let head_yaw = if (160..172).contains(&step) {
                (step - 160) as f32 * 0.04 // ~2.4 rad/s brisk head turn triggers natural blink
            } else {
                0.0
            };
            let out = fc.step(&FacialInput {
                citizen_id: 951,
                time: t,
                dt,
                valence: 0.35,
                look_target_local: Some(Vec3::new(0.0, 0.0, 1.25)),
                head_yaw_rad: head_yaw,
                speech_viseme: Some(sv),
                in_conversation: true,
                ..Default::default()
            });
            for k in 0..15 {
                peaks[k] = peaks[k].max(out.weights[k]);
            }
            if out.weights[VI_PP] > 0.60 {
                min_jaw_on_pp = min_jaw_on_pp.min(out.weights[AK_JAW_OPEN]);
            }
            if out.weights[VI_AA] > 0.60 {
                max_jaw_on_aa = max_jaw_on_aa.max(out.weights[AK_JAW_OPEN]);
            }
            max_close = max_close.max(out.weights[AK_MOUTH_CLOSE]);
            max_funnel = max_funnel.max(out.weights[AK_MOUTH_FUNNEL]);
            max_pucker = max_pucker.max(out.weights[AK_MOUTH_PUCKER]);
            max_brow_up = max_brow_up.max(
                out.weights[AK_BROW_INNER_UP]
                    .max(out.weights[AK_BROW_OUTER_UP_L])
                    .max(out.weights[AK_BROW_OUTER_UP_R]),
            );
            max_cheek = max_cheek.max(out.weights[AK_CHEEK_SQUINT_L]);
            max_aversion = max_aversion.max(out.gaze_offset_yaw_pitch[0].abs());
            if (15..32).contains(&step) && out.blink > 0.45 {
                onset_blink = true;
            }
            if (160..180).contains(&step) && out.blink > 0.45 {
                turn_blink = true;
            }
        }
        assert!(peaks[VI_PP] > 0.70 && peaks[VI_AA] > 0.70 && peaks[VI_O] > 0.75 && peaks[VI_FF] > 0.65 && peaks[VI_SIL] > 0.90);
        assert!(min_jaw_on_pp < 0.16 && max_jaw_on_aa > 0.28, "PP jaw={min_jaw_on_pp:.3} AA jaw={max_jaw_on_aa:.3}");
        assert!(max_close > 0.50 && max_funnel > 0.50 && max_pucker > 0.45);
        assert!(max_brow_up > 0.22 && max_cheek > 0.22, "stress brow={max_brow_up:.3} cheek={max_cheek:.3}");
        assert!(onset_blink && turn_blink, "natural blink on onset={onset_blink} & brisk turn={turn_blink}");
        assert!(max_aversion > 0.08, "cognitive gaze-aversion saccade: {max_aversion:.3} rad");
    }

    /// 14. Conversational speech-synced hand beats (clear of torso & held props) and active listener
    ///     head-nods, micro-torso lean, and relaxed standing weight-shift sway with locked feet.
    #[test]
    fn npc_live_motion_conversational_gestures_and_active_listener() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;

        // Speaker with speech-synced stress beats (both free hands and carrying a CoffeeCup!).
        let tl = SpeechVisemeTimeline::from_text("Wait—did you pay for coffee before the fog?!", 1.0, 0.0, 0.35, 0.20);
        let mut st_spk = LiveMotionState::new(961);
        let mut rich_spk = NpcRichState::default();
        rich_spk.social_state = SocialState::ChatTalk;
        rich_spk.valence = 0.35;
        let mut hand_min = Vec3::splat(f32::MAX);
        let mut hand_max = Vec3::splat(f32::MIN);
        let mut spk_frames = Vec::new();
        for step in 0..180 {
            let t = step as f64 * dt as f64;
            let sv = tl.sample((t as f32) % (tl.duration_s() + 0.05));
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich_spk, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 961,
                time: t,
                dt,
                rich: Some(&rich_spk),
                speaking_emphasis: sv.stress_beat,
                speaking_energy: sv.vocal_energy,
                conversation_partner_world: Some(Vec3::new(0.0, 1.60, 1.25)),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_spk, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            if step >= 20 {
                hand_min = hand_min.min(pose.pos[J_R_HAND]);
                hand_max = hand_max.max(pose.pos[J_R_HAND]);
                // Strictly clear of torso (never clipping inside chest!).
                assert!(
                    pose.pos[J_R_HAND].z >= pose.pos[J_SPINE2].z + 0.14,
                    "speaker right hand clipped torso: hand={:?} spine2={:?}",
                    pose.pos[J_R_HAND],
                    pose.pos[J_SPINE2]
                );
            }
            spk_frames.push(tel);
        }
        let spk_audit = print_and_assert_audit("conv_speaker_gestures", &spk_frames);
        assert!((hand_max - hand_min).length() > 0.08, "speaker hand gesture span");
        assert!(spk_audit.max_foot_slide_cm < 0.05 && spk_audit.max_joint_vel_deg_s <= 620.0);

        // Active listener: rhythmic nods, micro-torso lean, and pelvis weight-shift over locked feet.
        let mut st_lst = LiveMotionState::new(962);
        let mut rich_lst = NpcRichState::default();
        rich_lst.social_state = SocialState::ChatListen;
        rich_lst.valence = 0.30;
        let mut pitch_min = f32::MAX;
        let mut pitch_max = f32::MIN;
        let mut pel_x_min = f32::MAX;
        let mut pel_x_max = f32::MIN;
        let mut lst_frames = Vec::new();
        for step in 0..240 {
            let t = step as f64 * dt as f64;
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich_lst, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 962,
                time: t,
                dt,
                rich: Some(&rich_lst),
                listening_engagement: 0.92,
                conversation_partner_world: Some(Vec3::new(0.0, 1.60, 1.25)),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_lst, &base, &bind, &inp, |_, _| 0.0);
            if step >= 20 {
                let hf = pose.dq[J_HEAD] * Vec3::Z;
                let pitch = hf.y.atan2(hf.x.hypot(hf.z).max(0.05)).to_degrees();
                pitch_min = pitch_min.min(pitch);
                pitch_max = pitch_max.max(pitch);
                pel_x_min = pel_x_min.min(pose.pos[J_PELVIS].x);
                pel_x_max = pel_x_max.max(pose.pos[J_PELVIS].x);
            }
            lst_frames.push(tel);
        }
        let lst_audit = print_and_assert_audit("conv_active_listener", &lst_frames);
        assert!(pitch_max - pitch_min > 3.5, "listener head nod span: {:.2} deg", pitch_max - pitch_min);
        assert!(pel_x_max - pel_x_min > 0.015, "standing hold weight-shift sway: {:.4} m", pel_x_max - pel_x_min);
        assert!(lst_audit.max_foot_slide_cm < 0.05 && lst_audit.max_joint_vel_deg_s <= 620.0);
    }

    /// 15. Softer joint velocity band (`<= 620 deg/s`) and earlier warm greet initiation during
    ///     `BriefNod` approach (including free-left-hand wave when carrying a right-hand `CoffeeCup`).
    #[test]
    fn npc_live_motion_softer_velocity_band_and_early_warm_greet() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;
        let mut state = LiveMotionState::new(971);
        let mut phase = 0.0f64;
        let mut z = 0.0f32;
        let mut frames = Vec::with_capacity(120);
        let mut max_l_hand_y = 0.0f32;
        let mut r_hand_stay_coffee = true;

        for step in 0..120 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            rich.held_prop = HeldPropKind::CoffeeCup;
            rich.valence = 0.25;
            rich.expression.smile = 0.55;
            rich.behavior.reaction = NpcReactionKind::BriefNod;
            rich.behavior.alert_target = [0.2, 1.62, z + 2.8];
            rich.behavior.alert_weight = 0.65;
            let base = synthesize_locomotion_base_pose(&bind, 1.05, phase as f32, 0.0, rich.behavior.reaction, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 971,
                world_pos: Vec3::new(0.0, 0.0, z),
                speed: 1.05,
                gait_phase: phase as f32,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            if step >= 30 {
                max_l_hand_y = max_l_hand_y.max(pose.pos[J_L_HAND].y);
                if pose.pos[J_R_HAND].y > pose.pos[J_HEAD].y - 0.15 {
                    r_hand_stay_coffee = false;
                }
            }
            frames.push(tel);
            z += 1.05 * dt;
            phase = gait::advance_phase(phase, 1.05, dt as f64, 1.72);
        }
        let audit = print_and_assert_audit("early_warm_greet_cup", &frames);
        assert!(audit.max_joint_vel_deg_s <= 620.0, "vel {:.1} > 620 deg/s", audit.max_joint_vel_deg_s);
        assert!(audit.max_foot_slide_cm < 0.25 && audit.max_ground_err_cm < 0.40);
        assert!(
            max_l_hand_y > 1.38,
            "early warm approach with CoffeeCup should raise free left hand to greet: max_l_hand_y={max_l_hand_y:.3}"
        );
        assert!(r_hand_stay_coffee, "coffee-holding right hand must not wave awkwardly overhead");
    }

    /// 16. `Feeder` live-speech bridge: bit-exact OFF-parity when `npc_live_motion::enabled() == false`,
    ///     and full audio-synced viseme + physiological sweat/wetness plumbing into `HeroFrameOutput` when ON.
    #[test]
    fn npc_live_motion_feed_bridge_speech_visemes_and_off_parity() {
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(false);

        let bind = canonical_bip_bind();
        let mut lib = Library::default();
        lib.vertices.resize(8, eo_agents::AgentVertex::default());
        lib.indices = vec![0, 1, 2, 2, 3, 0];
        lib.meshes.push(GpuMesh {
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            pad: [0, LIVE_POSE_JOINTS as u32, 0],
            ..Default::default()
        });
        lib.models.push(GpuModel {
            meshes: [0; LODS],
            class: CLASS_PERSON,
            joints: LIVE_POSE_JOINTS as u32,
            radius: 1.0,
            ..Default::default()
        });
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);
        lib.meta.motion.group_bind.push(bind.to_vec());
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_seconds = [1.0; 4];
        for _ in 0..LIVE_POSE_JOINTS {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }
        let lib = Arc::new(lib);

        let frame = Frame {
            time: 2.0,
            regions: vec![AgentBuffer {
                origin: [0.0, 0.0],
                walkers: vec![AgentInstance {
                    pos: [0.0, 0.0, 2.2],
                    heading: std::f32::consts::PI,
                    speed: 0.0,
                    anim: 0.0,
                    kind: KIND_WALKER_BASE,
                    flags: 0,
                    id: 4001,
                }],
                npc_rich: vec![NpcRichState {
                    walker_id: 4001,
                    citizen_id: 8080,
                    social_state: SocialState::ChatTalk,
                    valence: 0.35,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };

        let mut sv = SpeechVisemeInput {
            jaw_open: 0.52,
            lip_round: 0.90,
            vocal_energy: 0.92,
            stress_beat: 0.85,
            is_speaking: true,
            emotion_valence: 0.40,
            ..Default::default()
        };
        sv.visemes[VI_SIL] = 0.0;
        sv.visemes[VI_O] = 0.95;

        let mut cues = HashMap::new();
        cues.insert(
            8080u64,
            LiveCitizenSpeechCue {
                speech_viseme: Some(sv),
                listening_engagement: 0.0,
                listening_nod: 0.0,
                conversation_partner_world: Some([0.0, 1.60, 0.9]),
                rain_wetness_override: Some(0.82),
                sweat_exertion: 0.78,
            },
        );

        let make_feeder = || {
            let mut f = Feeder::new(Arc::clone(&lib), Ground::Flat, None, 7).unwrap();
            f.hero = FeedHeroConfig { live_pose: true, max_live_slots: 16, live_radius_m: 22.0, ..Default::default() };
            f.context = FeedContext { cam_pos: [0.0, 1.6, 0.0], ev100: 12.0, rain_wetness: 0.10, ..Default::default() };
            f
        };

        // 1. OFF-PARITY: with npc_live_motion OFF, populated live_speech produces BIT-EXACT baseline output.
        let mut f_off_plain = make_feeder();
        let mut f_off_cued = make_feeder();
        f_off_cued.set_live_speech(cues.clone());
        let (mut a_plain, mut a_cued) = (vec![], vec![]);
        f_off_plain.build(&frame, &mut a_plain);
        f_off_cued.build(&frame, &mut a_cued);
        assert_eq!(a_plain, a_cued, "OFF parity: GpuAgent output must be bit-exact");
        assert_eq!(f_off_plain.hero_output.live_bones, f_off_cued.hero_output.live_bones, "OFF parity: live_bones");
        assert_eq!(f_off_plain.hero_output.morph_weights, f_off_cued.hero_output.morph_weights, "OFF parity: morph_weights");
        assert_eq!(f_off_plain.hero_output.instances, f_off_cued.hero_output.instances, "OFF parity: HeroInstanceData");
        assert!(f_off_cued.last_live_motion_telemetry(8080).is_none());

        // 2. ON: audio-synced visemes, ARKit rounding/jaw, exertion flush, and per-citizen wetness flow cleanly!
        npc_live_motion::set_enabled(true);
        let mut f_on = make_feeder();
        f_on.set_live_speech(cues);
        let mut a_on = vec![];
        f_on.build(&frame, &mut a_on);
        assert_eq!(f_on.hero_output.instances.len(), 1);
        assert_eq!(f_on.hero_output.morph_weights.len(), HERO_MORPH_WEIGHTS);
        let w = &f_on.hero_output.morph_weights;
        assert!(w[VI_O] > 0.70, "VI_O viseme flowed through Feeder -> HeroFrameOutput: {}", w[VI_O]);
        assert!(w[AK_MOUTH_FUNNEL] > 0.55, "AK_MOUTH_FUNNEL coupled: {}", w[AK_MOUTH_FUNNEL]);
        assert!(w[AK_JAW_OPEN] > 0.25, "AK_JAW_OPEN coupled: {}", w[AK_JAW_OPEN]);
        let inst = f_on.hero_output.instances[0];
        assert!((inst.hair_dynamics[3] - 0.82).abs() < 1e-4, "per-citizen rain wetness override: {}", inst.hair_dynamics[3]);
        assert!(inst.physiology[0] > 0.25, "exertion/sweat flush flowed to HeroInstanceData: {}", inst.physiology[0]);
        assert!(f_on.last_live_motion_telemetry(8080).is_some());
    }

    fn assert_strict_story_gates(name: &str, frames: &[NpcPoseTelemetry]) -> eo_agents::npc_live_motion::BiomechAudit {
        let audit = print_and_assert_audit(name, frames);
        assert!(
            audit.max_bone_drift_mm <= 0.01,
            "{name}: bone drift {:.4} mm > 0.01 mm",
            audit.max_bone_drift_mm
        );
        assert!(
            audit.max_foot_slide_cm < 0.25,
            "{name}: foot slide {:.4} cm >= 0.25 cm",
            audit.max_foot_slide_cm
        );
        assert!(
            audit.max_ground_err_cm < 0.40,
            "{name}: ground error {:.4} cm >= 0.40 cm",
            audit.max_ground_err_cm
        );
        assert!(
            audit.max_joint_vel_deg_s < 640.0,
            "{name}: peak joint velocity {:.1} deg/s >= 640 deg/s",
            audit.max_joint_vel_deg_s
        );
        assert_eq!(audit.hyper_ext_count, 0, "{name}: hyper-extension violation");
        audit
    }

    /// 17. Living-City Choreography: `ShoveRecoil` -> `PushBack` -> `BrawlGuard` ->
    ///     `BrawlWindup` -> `BrawlStrike` -> `BrawlGuard` with full biomechanical gates.
    #[test]
    fn npc_live_motion_shove_pushback_and_brawl_sequence() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;
        let rich = NpcRichState::default();

        // A. ShoveRecoil knockback + catch-step + arms whipping out + pain/shock facial drive.
        let mut st_shove = LiveMotionState::new(1101);
        let mut fc_shove = FacialController::default();
        let mut shove_frames = Vec::with_capacity(90);
        let mut min_spine2_z = f32::MAX;
        let mut max_arm_spread = 0.0f32;
        let mut catch_step_seen = false;
        let mut peak_squint = 0.0f32;
        let mut peak_jaw_shock = 0.0f32;
        for step in 0..90 {
            let t = step as f64 * dt as f64;
            let action = if step < 12 {
                ActionChoreography::None
            } else if step < 66 {
                let ph = (step - 12) as f32 / 54.0;
                ActionChoreography::ShoveRecoil {
                    intensity: 0.95,
                    dir_local_xz: [0.0, -1.0],
                    phase: ph,
                }
            } else {
                ActionChoreography::None
            };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 1101,
                time: t,
                dt,
                rich: Some(&rich),
                action,
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_shove, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose), "ShoveRecoil step={step}: non-finite pose");
            if (16..55).contains(&step) {
                min_spine2_z = min_spine2_z.min(pose.pos[J_SPINE2].z);
                max_arm_spread = max_arm_spread.max(pose.pos[J_L_HAND].x - pose.pos[J_R_HAND].x);
                if !(tel.l_contact && tel.r_contact) && (tel.l_contact || tel.r_contact) {
                    catch_step_seen = true;
                }
            }
            let af = st_shove.last_action_facial_drives();
            let fout = fc_shove.step(&FacialInput {
                citizen_id: 1101,
                time: t,
                dt,
                shove_pain: af.shove_pain,
                surprise: af.surprise,
                anger: af.anger,
                ..Default::default()
            });
            peak_squint = peak_squint.max(fout.weights[AK_EYE_SQUINT_L]);
            peak_jaw_shock = peak_jaw_shock.max(fout.weights[AK_JAW_OPEN]);
            shove_frames.push(tel);
        }
        assert_strict_story_gates("action_shove_recoil", &shove_frames);
        assert!(min_spine2_z < -0.08, "ShoveRecoil knockback pushes torso back: min_z={min_spine2_z:.3}");
        assert!(max_arm_spread > 0.62, "ShoveRecoil whips arms out for balance: spread={max_arm_spread:.3}");
        assert!(catch_step_seen, "ShoveRecoil should release staggered catch-step while keeping pivot planted");
        assert!(peak_squint > 0.50 && peak_jaw_shock > 0.25, "ShoveRecoil pain/shock face: squint={peak_squint:.2} jaw={peak_jaw_shock:.2}");

        // B. PushBack forward lean + dual-palm chest shove thrust.
        let mut st_push = LiveMotionState::new(1102);
        let mut push_frames = Vec::with_capacity(72);
        let mut peak_dual_reach = 0.0f32;
        for step in 0..72 {
            let t = step as f64 * dt as f64;
            let ph = (step as f32 / 60.0).min(1.0);
            let action = if step < 60 {
                ActionChoreography::PushBack { phase: ph }
            } else {
                ActionChoreography::None
            };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput { citizen_key: 1102, time: t, dt, rich: Some(&rich), action, ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_push, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            let dual_z = (pose.pos[J_L_HAND].z - pose.pos[J_SPINE2].z).min(pose.pos[J_R_HAND].z - pose.pos[J_SPINE2].z);
            peak_dual_reach = peak_dual_reach.max(dual_z);
            push_frames.push(tel);
        }
        assert_strict_story_gates("action_push_back", &push_frames);
        assert!(peak_dual_reach > 0.34, "PushBack dual-palm shove forward reach: {peak_dual_reach:.3} m");

        // C. Full BrawlGuard -> BrawlWindup -> BrawlStrike -> BrawlGuard chain.
        let mut st_brawl = LiveMotionState::new(1103);
        let mut brawl_frames = Vec::with_capacity(180);
        let mut windup_r_z = f32::MAX;
        let mut strike_r_z = f32::MIN;
        let mut guard_hands_raised = false;
        for step in 0..180 {
            let t = step as f64 * dt as f64;
            let action = if step < 45 {
                ActionChoreography::BrawlGuard { phase: step as f32 * dt * 1.4 }
            } else if step < 75 {
                ActionChoreography::BrawlWindup { phase: (step - 45) as f32 / 30.0 }
            } else if step < 120 {
                ActionChoreography::BrawlStrike { phase: (step - 75) as f32 / 45.0 }
            } else {
                ActionChoreography::BrawlGuard { phase: (step - 120) as f32 * dt * 1.4 }
            };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput { citizen_key: 1103, time: t, dt, rich: Some(&rich), action, ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_brawl, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            if step == 35 && pose.pos[J_L_HAND].y > pose.pos[J_SPINE2].y - 0.08 && pose.pos[J_R_HAND].y > pose.pos[J_SPINE2].y - 0.08 {
                guard_hands_raised = true;
            }
            if (60..75).contains(&step) {
                windup_r_z = windup_r_z.min(pose.pos[J_R_HAND].z - pose.pos[J_SPINE2].z);
            }
            if (85..105).contains(&step) {
                strike_r_z = strike_r_z.max(pose.pos[J_R_HAND].z - pose.pos[J_SPINE2].z);
            }
            brawl_frames.push(tel);
        }
        assert_strict_story_gates("action_brawl_chain", &brawl_frames);
        assert!(guard_hands_raised, "BrawlGuard holds fists near chin/cheek");
        assert!(windup_r_z < 0.20, "BrawlWindup cocks rear right fist back: {windup_r_z:.3}");
        assert!(strike_r_z > 0.42, "BrawlStrike extends right fist crisply: {strike_r_z:.3}");
    }

    /// 18. Living-City Choreography: `HandsUpSurrender` (with 10–14 Hz adrenaline tremor + terror face),
    ///     `CrouchTakeCover` (deep crouch + shielding forearms + darting eyes), and `Dial911Covert`
    ///     (clean right-ear phone hold with zero head/ear clipping + covert glances).
    #[test]
    fn npc_live_motion_robbery_surrender_cover_and_dial911() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;
        let rich = NpcRichState::default();

        // A. HandsUpSurrender -> abrupt switch into CrouchTakeCover.
        let mut st_rob = LiveMotionState::new(1201);
        let mut fc_rob = FacialController::default();
        let mut rob_frames = Vec::with_capacity(210);
        let mut hands_up_ok = false;
        let mut trem_min = Vec3::splat(f32::MAX);
        let mut trem_max = Vec3::splat(f32::MIN);
        let mut min_crouch_pelvis_y = f32::MAX;
        let mut min_cover_hand_head_dist = f32::MAX;
        let mut dart_eye_min = f32::MAX;
        let mut dart_eye_max = f32::MIN;
        let mut peak_eye_wide = 0.0f32;
        let mut peak_brow_inner = 0.0f32;
        let mut peak_mouth_stretch = 0.0f32;
        let mut min_fear_flush = f32::MAX;

        for step in 0..210 {
            let t = step as f64 * dt as f64;
            let action = if step < 100 {
                ActionChoreography::HandsUpSurrender { tremble: 0.90 }
            } else {
                ActionChoreography::CrouchTakeCover { phase: ((step - 100) as f32 / 30.0).min(1.0) }
            };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput { citizen_key: 1201, time: t, dt, rich: Some(&rich), action, ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_rob, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            if (35..95).contains(&step) {
                if pose.pos[J_L_HAND].y > pose.pos[J_HEAD].y - 0.12 && pose.pos[J_R_HAND].y > pose.pos[J_HEAD].y - 0.12 {
                    hands_up_ok = true;
                }
                trem_min = trem_min.min(pose.pos[J_R_HAND]);
                trem_max = trem_max.max(pose.pos[J_R_HAND]);
            }
            if step >= 130 {
                min_crouch_pelvis_y = min_crouch_pelvis_y.min(pose.pos[J_PELVIS].y);
                let head_center = pose.pos[J_HEAD] + pose.dq[J_HEAD] * Vec3::new(0.0, 0.05, 0.01);
                min_cover_hand_head_dist = min_cover_hand_head_dist
                    .min((pose.pos[J_L_HAND] - head_center).length())
                    .min((pose.pos[J_R_HAND] - head_center).length());
                dart_eye_min = dart_eye_min.min(tel.eye_yaw_deg);
                dart_eye_max = dart_eye_max.max(tel.eye_yaw_deg);
            }
            let af = st_rob.last_action_facial_drives();
            let fout = fc_rob.step(&FacialInput {
                citizen_id: 1201,
                time: t,
                dt,
                fear_terror: af.fear_terror,
                surprise: af.surprise,
                ..Default::default()
            });
            peak_eye_wide = peak_eye_wide.max(fout.weights[AK_EYE_WIDE_L].min(fout.weights[AK_EYE_WIDE_R]));
            peak_brow_inner = peak_brow_inner.max(fout.weights[AK_BROW_INNER_UP]);
            peak_mouth_stretch = peak_mouth_stretch.max(fout.weights[AK_MOUTH_STRETCH_L].min(fout.weights[AK_MOUTH_STRETCH_R]));
            min_fear_flush = min_fear_flush.min(fout.flush);
            rob_frames.push(tel);
        }
        assert_strict_story_gates("action_surrender_to_cover", &rob_frames);
        let trem_mm = (trem_max - trem_min).length() * 1000.0;
        assert!(hands_up_ok, "HandsUpSurrender raises both hands to head/shoulder height");
        assert!(trem_mm > 3.0 && trem_mm < 25.0, "HandsUpSurrender adrenaline tremor span: {trem_mm:.2} mm");
        assert!(min_crouch_pelvis_y < 0.72, "CrouchTakeCover deep defensive knee bend: pelvis_y={min_crouch_pelvis_y:.3}");
        assert!(min_cover_hand_head_dist > 0.14, "CrouchTakeCover forearms clear skull cleanly: {min_cover_hand_head_dist:.3} m");
        assert!(dart_eye_max - dart_eye_min > 18.0, "CrouchTakeCover rapid darting eyes: {:.1} deg", dart_eye_max - dart_eye_min);
        assert!(
            peak_eye_wide > 0.70 && peak_brow_inner > 0.70 && peak_mouth_stretch > 0.55 && min_fear_flush < -0.10,
            "Terrified robbery morphs: wide={peak_eye_wide:.2} brow={peak_brow_inner:.2} stretch={peak_mouth_stretch:.2} flush={min_fear_flush:.2}"
        );

        // B. Dial911Covert: phone cleanly at right ear (zero head/ear clipping) + watchful covert glances.
        let mut st_911 = LiveMotionState::new(1202);
        let mut frames_911 = Vec::with_capacity(120);
        let mut rich_911 = NpcRichState::default();
        rich_911.behavior.alert_target = [2.5, 1.60, 1.2];
        rich_911.behavior.alert_weight = 0.90;
        let mut min_ear_clip_dist = f32::MAX;
        let mut max_ear_reach_dist = 0.0f32;
        let mut max_covert_eye_split = 0.0f32;
        for step in 0..120 {
            let t = step as f64 * dt as f64;
            let action = ActionChoreography::Dial911Covert { phase: t as f32 };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich_911, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 1202,
                time: t,
                dt,
                rich: Some(&rich_911),
                action,
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_911, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            if step >= 30 {
                let head_center = pose.pos[J_HEAD] + pose.dq[J_HEAD] * Vec3::new(0.0, 0.055, 0.015);
                let d_hand = (pose.pos[J_R_HAND] - head_center).length();
                min_ear_clip_dist = min_ear_clip_dist.min(d_hand);
                max_ear_reach_dist = max_ear_reach_dist.max(d_hand);
                max_covert_eye_split = max_covert_eye_split.max((tel.eye_yaw_deg - tel.head_yaw_deg).abs());
            }
            frames_911.push(tel);
        }
        assert_strict_story_gates("action_dial_911_covert", &frames_911);
        assert!(
            min_ear_clip_dist > 0.12 && max_ear_reach_dist < 0.26,
            "Dial911Covert phone hand cleanly outside right ear with zero clipping: [{min_ear_clip_dist:.3}..{max_ear_reach_dist:.3}] m"
        );
        assert!(max_covert_eye_split > 10.0, "Dial911Covert watchful covert eye glance: {max_covert_eye_split:.1} deg");
    }

    /// 19. Living-City Choreography: `CarDoorStruggle` -> `CurbTumble` on a 5% SF street slope.
    #[test]
    fn npc_live_motion_carjack_struggle_and_curb_tumble() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;
        let rich = NpcRichState::default();
        let ground = |_x: f64, z: f64| z * 0.05;

        let mut st = LiveMotionState::new(1301);
        let mut frames = Vec::with_capacity(180);
        let mut spine_yaw_min = f32::MAX;
        let mut spine_yaw_max = f32::MIN;
        let mut min_tumble_pel_y = f32::MAX;
        for step in 0..180 {
            let t = step as f64 * dt as f64;
            let action = if step < 90 {
                ActionChoreography::CarDoorStruggle { phase: step as f32 * dt * 1.1 }
            } else if step < 156 {
                ActionChoreography::CurbTumble { phase: (step - 90) as f32 / 66.0 }
            } else {
                ActionChoreography::None
            };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.05, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput { citizen_key: 1301, time: t, dt, rich: Some(&rich), action, ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st, &base, &bind, &inp, ground);
            assert!(is_pose_finite(&pose));
            if (15..90).contains(&step) {
                let fwd = pose.dq[J_SPINE2] * Vec3::Z;
                let sy = fwd.x.atan2(fwd.z).to_degrees();
                spine_yaw_min = spine_yaw_min.min(sy);
                spine_yaw_max = spine_yaw_max.max(sy);
            }
            if (98..140).contains(&step) {
                min_tumble_pel_y = min_tumble_pel_y.min(pose.pos[J_PELVIS].y);
            }
            frames.push(tel);
        }
        assert_strict_story_gates("action_carjack_tumble", &frames);
        assert!(spine_yaw_max - spine_yaw_min > 18.0, "CarDoorStruggle torso torque: {:.1} deg", spine_yaw_max - spine_yaw_min);
        assert!(min_tumble_pel_y < 0.78, "CurbTumble low stumble drop: pelvis_y={min_tumble_pel_y:.3}");
    }

    /// 20. Living-City Choreography: `WallLeanRelaxed`, `SmokePuffIdle`, `BuskerPlay`,
    ///     `AudienceClap`, and `UnhousedSitRest` — all grounded, fluid, and biomedically verified.
    #[test]
    fn npc_live_motion_hangout_wall_lean_smoke_busker_clap_and_sit_rest() {
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;
        let rich = NpcRichState::default();

        // A. WallLeanRelaxed (reclined shoulders behind pelvis, locked feet).
        let mut st_wall = LiveMotionState::new(1401);
        let mut wall_frames = Vec::with_capacity(90);
        let mut wall_recline_ok = false;
        for step in 0..90 {
            let t = step as f64 * dt as f64;
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 1401,
                time: t,
                dt,
                rich: Some(&rich),
                action: ActionChoreography::WallLeanRelaxed { phase: t as f32 },
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_wall, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            if step == 75 && pose.pos[J_SPINE2].z < pose.pos[J_PELVIS].z - 0.03 {
                wall_recline_ok = true;
            }
            wall_frames.push(tel);
        }
        assert_strict_story_gates("action_wall_lean", &wall_frames);
        assert!(wall_recline_ok, "WallLeanRelaxed reclines upper back behind pelvis");

        // B. SmokePuffIdle: full 0.0..1.0 multi-phase cycle (hold -> mouth -> inhale -> exhale head tilt -> rest).
        let mut st_smoke = LiveMotionState::new(1402);
        let mut smoke_frames = Vec::with_capacity(240);
        let mut hand_y_hold = 0.0f32;
        let mut hand_y_mouth = 0.0f32;
        let mut inhale_lift_peak = 0.0f32;
        let mut exhale_head_pitch_max = f32::MIN;
        let mut hold_head_pitch = 0.0f32;
        for step in 0..240 {
            let t = step as f64 * dt as f64;
            let ph = (step as f32 / 240.0).rem_euclid(1.0);
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 1402,
                time: t,
                dt,
                rich: Some(&rich),
                action: ActionChoreography::SmokePuffIdle { phase: ph },
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_smoke, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            let hf = pose.dq[J_HEAD] * Vec3::Z;
            let h_pitch_deg = hf.y.atan2(hf.x.hypot(hf.z).max(0.05)).to_degrees();
            if step == 24 {
                hand_y_hold = pose.pos[J_R_HAND].y;
                hold_head_pitch = h_pitch_deg;
            } else if step == 112 {
                // phase ~ 0.467: mouth inhale hold
                hand_y_mouth = pose.pos[J_R_HAND].y;
                let head_center = pose.pos[J_HEAD] + pose.dq[J_HEAD] * Vec3::new(0.0, 0.05, 0.01);
                assert!(
                    (pose.pos[J_R_HAND] - head_center).length() > 0.14,
                    "SmokePuffIdle hand must stay clear of face/lips"
                );
            }
            if (0.40..=0.56).contains(&ph) {
                inhale_lift_peak = inhale_lift_peak.max(tel.breath_chest_lift_mm);
            }
            if (0.58..=0.82).contains(&ph) {
                exhale_head_pitch_max = exhale_head_pitch_max.max(h_pitch_deg);
            }
            smoke_frames.push(tel);
        }
        assert_strict_story_gates("action_smoke_puff", &smoke_frames);
        assert!(hand_y_mouth > hand_y_hold + 0.22, "SmokePuffIdle raises hand to mouth: hold={hand_y_hold:.3} mouth={hand_y_mouth:.3}");
        assert!(inhale_lift_peak > 3.0, "SmokePuffIdle chest-lift inhale: {inhale_lift_peak:.2} mm");
        assert!(
            exhale_head_pitch_max > hold_head_pitch + 4.5,
            "SmokePuffIdle upward head tilt exhale: hold={hold_head_pitch:.1} exhale={exhale_head_pitch_max:.1} deg"
        );

        // C. BuskerPlay & AudienceClap rhythmic movement.
        for (label, id, is_busker) in [("action_busker_play", 1403u64, true), ("action_audience_clap", 1404u64, false)] {
            let mut st = LiveMotionState::new(id);
            let mut frames = Vec::with_capacity(120);
            let mut r_min = Vec3::splat(f32::MAX);
            let mut r_max = Vec3::splat(f32::MIN);
            for step in 0..120 {
                let t = step as f64 * dt as f64;
                let action = if is_busker {
                    ActionChoreography::BuskerPlay { phase: t as f32 }
                } else {
                    ActionChoreography::AudienceClap { phase: t as f32 }
                };
                let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
                let inp = LiveMotionInput { citizen_key: id, time: t, dt, rich: Some(&rich), action, ..Default::default() };
                let (pose, tel) = npc_live_motion::step_npc_pose(&mut st, &base, &bind, &inp, |_, _| 0.0);
                assert!(is_pose_finite(&pose));
                if step >= 20 {
                    r_min = r_min.min(pose.pos[J_R_HAND]);
                    r_max = r_max.max(pose.pos[J_R_HAND]);
                }
                frames.push(tel);
            }
            assert_strict_story_gates(label, &frames);
            assert!((r_max - r_min).length() > 0.08, "{label}: rhythmic hand motion span {:.3} m", (r_max - r_min).length());
        }

        // D. UnhousedSitRest grounded seated rest + smooth stand-up recovery.
        let mut st_sit = LiveMotionState::new(1405);
        let mut sit_frames = Vec::with_capacity(150);
        let mut min_sit_pelvis_y = f32::MAX;
        for step in 0..150 {
            let t = step as f64 * dt as f64;
            let action = if step < 105 {
                ActionChoreography::UnhousedSitRest { phase: t as f32 }
            } else {
                ActionChoreography::None
            };
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput { citizen_key: 1405, time: t, dt, rich: Some(&rich), action, ..Default::default() };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_sit, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            if step == 60 {
                min_sit_pelvis_y = min_sit_pelvis_y.min(pose.pos[J_PELVIS].y);
            }
            sit_frames.push(tel);
        }
        let sit_audit = assert_strict_story_gates("action_unhoused_sit", &sit_frames);
        assert!(min_sit_pelvis_y < 0.52, "UnhousedSitRest grounded seated pelvis_y={min_sit_pelvis_y:.3}");
        assert!(sit_audit.breath_lift_span_mm > 1.2, "UnhousedSitRest calm breathing span: {:.2} mm", sit_audit.breath_lift_span_mm);
    }

    /// 21. Round 4 Polish (#48) & Bit-Exact Off-Parity for `ActionChoreography`:
    ///     - Two speakers get distinct deterministic conversational gesture spans (`0.72x..1.25x`).
    ///     - Friendly `WarmGreet` wave arm decays smoothly once speaker walks past / back-turns.
    ///     - `LivePosePool` with `ActionChoreography` set stays bit-exact when `npc_live_motion` is OFF.
    #[test]
    fn npc_live_motion_r4_polish_asymmetry_greet_decay_and_action_off_parity() {
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(false);
        let bind = canonical_bip_bind();
        let dt = 1.0f32 / 60.0;

        // 1. S7 polish: per-citizen conversational gesture amplitude & cadence asymmetry (0.72x..1.25x).
        let (amp_low, cad_low) = conversational_gesture_profile(7001, Some(0.05), 0.10);
        let (amp_high, cad_high) = conversational_gesture_profile(7002, Some(0.95), 0.85);
        assert!((0.72..=1.25).contains(&amp_low) && (0.72..=1.25).contains(&cad_low));
        assert!((0.72..=1.25).contains(&amp_high) && (0.72..=1.25).contains(&cad_high));

        let measure_span = |key: u64, soc: Option<f32>, arousal: f32| -> f32 {
            let tl = SpeechVisemeTimeline::from_text("Wait—did you pay for coffee before the fog?!", 1.0, 0.0, 0.35, 0.20);
            let mut st = LiveMotionState::new(key);
            let mut rich = NpcRichState::default();
            rich.social_state = SocialState::ChatTalk;
            rich.valence = 0.35;
            rich.arousal = arousal;
            let mut mn = Vec3::splat(f32::MAX);
            let mut mx = Vec3::splat(f32::MIN);
            for step in 0..180 {
                let t = step as f64 * dt as f64;
                let speaking = step < 110;
                let sv = if speaking {
                    tl.sample((t as f32) % (tl.duration_s() + 0.05))
                } else {
                    SpeechVisemeInput::default()
                };
                let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
                let inp = LiveMotionInput {
                    citizen_key: key,
                    time: t,
                    dt,
                    rich: Some(&rich),
                    speaking_emphasis: if speaking { sv.stress_beat } else { 0.0 },
                    speaking_energy: if speaking { sv.vocal_energy } else { 0.0 },
                    listening_engagement: if speaking { 0.0 } else { 0.85 },
                    personality_sociability: soc,
                    ..Default::default()
                };
                let (pose, _) = npc_live_motion::step_npc_pose(&mut st, &base, &bind, &inp, |_, _| 0.0);
                if step >= 15 {
                    mn = mn.min(pose.pos[J_R_HAND]);
                    mx = mx.max(pose.pos[J_R_HAND]);
                }
            }
            (mx - mn).length()
        };
        let span_a = measure_span(7001, Some(0.05), 0.10);
        let span_b = measure_span(7002, Some(0.95), 0.85);
        assert!(
            (span_b - span_a).abs() > 0.03,
            "two dialogue speakers must have distinct gesture spans: A={span_a:.3} m B={span_b:.3} m"
        );

        // 2. S3 polish: WarmGreet wave arm lowers smoothly once speaker walks past greeted actor.
        let mut st_greet = LiveMotionState::new(7003);
        let mut z = 0.0f32;
        let mut phase = 0.0f64;
        let actor_z = 3.0f32;
        let mut approach_peak_y = 0.0f32;
        let mut passed_end_y = 0.0f32;
        let mut greet_frames = Vec::with_capacity(240);
        for step in 0..240 {
            let t = step as f64 * dt as f64;
            let mut rich = NpcRichState::default();
            rich.valence = 0.30;
            rich.behavior.reaction = NpcReactionKind::WarmGreet;
            rich.behavior.alert_target = [0.6, 1.62, actor_z];
            rich.behavior.alert_weight = 0.90;
            let base = synthesize_locomotion_base_pose(&bind, 1.25, phase as f32, 0.0, rich.behavior.reaction, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 7003,
                world_pos: Vec3::new(0.0, 0.0, z),
                speed: 1.25,
                gait_phase: phase as f32,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = npc_live_motion::step_npc_pose(&mut st_greet, &base, &bind, &inp, |_, _| 0.0);
            if z < actor_z - 0.3 {
                approach_peak_y = approach_peak_y.max(pose.pos[J_R_HAND].y);
            }
            if step == 239 {
                passed_end_y = pose.pos[J_R_HAND].y;
            }
            greet_frames.push(tel);
            z += 1.25 * dt;
            phase = gait::advance_phase(phase, 1.25, dt as f64, 1.72);
        }
        assert_strict_story_gates("s3_warm_greet_passby", &greet_frames);
        assert!(
            approach_peak_y > 1.42 && passed_end_y < approach_peak_y - 0.25,
            "WarmGreet should raise on approach ({approach_peak_y:.3}) and decay cleanly after pass-by ({passed_end_y:.3})"
        );

        // 3. Bit-exact OFF-parity on LivePosePool with ActionChoreography populated, and active ON verification!
        let mut lib = Library::default();
        lib.vertices.resize(8, eo_agents::AgentVertex::default());
        lib.indices = vec![0, 1, 2, 2, 3, 0];
        lib.meshes.push(GpuMesh {
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            pad: [0, LIVE_POSE_JOINTS as u32, 0],
            ..Default::default()
        });
        lib.models.push(GpuModel {
            meshes: [0; LODS],
            class: CLASS_PERSON,
            joints: LIVE_POSE_JOINTS as u32,
            radius: 1.0,
            ..Default::default()
        });
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);
        lib.meta.motion.group_bind.push(bind.to_vec());
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_seconds = [1.0; 4];
        for _ in 0..LIVE_POSE_JOINTS {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }

        let agent = GpuAgent { pos: [0.0, 0.0, 0.0], model: 0, rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, ..Default::default() };
        let rich = NpcRichState { citizen_id: 7010, ..Default::default() };
        let req = LiveHeroRequest {
            citizen_key: 7010,
            agent_index: 0,
            agent: &agent,
            rich: Some(&rich),
            region_origin: [0.0, 0.0],
            dist_to_cam: 3.0,
            seated_wheel_local: None,
            seated_steer_rad: 0.0,
            ev100: 12.5,
            cold_fog: 0.0,
            rain_wetness: 0.0,
            wind_world: Vec3::ZERO,
            emit_strands: false,
            pose_override: None,
        };

        let mut pool_plain = LivePosePool::new(8);
        let mut pool_action = LivePosePool::new(8);
        pool_action.set_action_choreography(7010, ActionChoreography::HandsUpSurrender { tremble: 0.95 });
        let (out_plain, _) = pool_plain.evaluate(&lib, &[req], 1.0, |_, _| 0.0);
        let (out_action_off, _) = pool_action.evaluate(&lib, &[req], 1.0, |_, _| 0.0);
        assert_eq!(out_plain.live_bones, out_action_off.live_bones, "OFF parity: live_bones with ActionChoreography");
        assert_eq!(out_plain.morph_weights, out_action_off.morph_weights, "OFF parity: morph_weights with ActionChoreography");
        assert_eq!(out_plain.instances, out_action_off.instances, "OFF parity: HeroInstanceData with ActionChoreography");

        // Turn live motion ON: ActionChoreography drives hands up + terrified morphs + mouth_open_ao!
        npc_live_motion::set_enabled(true);
        let mut pool_on = LivePosePool::new(8);
        pool_on.set_action_choreography(7010, ActionChoreography::HandsUpSurrender { tremble: 0.95 });
        let mut last_eval = None;
        for step in 0..30 {
            let t = 1.0 + step as f64 * dt as f64;
            let (_out, evals) = pool_on.evaluate(&lib, &[req], t, |_, _| 0.0);
            last_eval = evals.into_iter().next();
        }
        let ev = last_eval.expect("evaluated hero");
        assert!(ev.right_hand.wrist.y > 1.40 && ev.left_hand.wrist.y > 1.40, "HandsUpSurrender wrists raised: L={} R={}", ev.left_hand.wrist.y, ev.right_hand.wrist.y);
        assert!(ev.facial.weights[AK_EYE_WIDE_L] > 0.70, "fear wide eyes: {}", ev.facial.weights[AK_EYE_WIDE_L]);
        assert!(ev.facial.weights[AK_BROW_INNER_UP] > 0.70, "fear raised inner brow: {}", ev.facial.weights[AK_BROW_INNER_UP]);
        assert!(ev.facial.weights[AK_MOUTH_STRETCH_L] > 0.55, "fear mouth stretch: {}", ev.facial.weights[AK_MOUTH_STRETCH_L]);
        assert!(ev.facial.mouth_open_ao > 0.14, "fear parted mouth AO: {}", ev.facial.mouth_open_ao);
    }

    fn make_synthetic_live_lib() -> Arc<Library> {
        let bind = canonical_bip_bind();
        let mut lib = Library::default();
        lib.vertices.resize(8, eo_agents::AgentVertex::default());
        lib.indices = vec![0, 1, 2, 2, 3, 0];
        lib.meshes.push(GpuMesh {
            first_index: 0,
            index_count: 6,
            base_vertex: 0,
            pad: [0, LIVE_POSE_JOINTS as u32, 0],
            ..Default::default()
        });
        lib.models.push(GpuModel {
            meshes: [0; LODS],
            class: CLASS_PERSON,
            joints: LIVE_POSE_JOINTS as u32,
            radius: 1.0,
            ..Default::default()
        });
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);
        lib.meta.motion.group_bind.push(bind.to_vec());
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_seconds = [1.0; 4];
        for _ in 0..LIVE_POSE_JOINTS {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }
        Arc::new(lib)
    }

    /// 22. Wave 2 `eo-agents` Integration: end-to-end `NpcActionCue` -> `LivePosePool` ->
    ///     `ActionChoreography`, `FacialInput::from_rich` (`fear_terror`/`shove_pain`/`mouth_open_ao`),
    ///     explicit `set_action_choreography` precedence, and bit-exact OFF-parity.
    #[test]
    fn npc_live_motion_action_cue_pool_facial_and_off_parity() {
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(false);
        let lib = make_synthetic_live_lib();
        let dt = 1.0f32 / 60.0;

        // 1. Direct mapping unit checks: rotated world->local `action_dir_xz` & all cue variants.
        let rot_east = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2); // facing +X
        let shove_beh = NpcBehaviorCue {
            action_cue: NpcActionCue::ShoveRecoil,
            action_phase: 0.30,
            action_dir_xz: [-1.0, 0.0], // pushed West = directly backward (-Z local)
            shove_pain: 0.88,
            ..Default::default()
        };
        match action_choreography_from_behavior(&shove_beh, rot_east, 2.0) {
            ActionChoreography::ShoveRecoil { intensity, dir_local_xz, phase } => {
                assert!((intensity - 0.88).abs() < 1e-4);
                assert!((phase - 0.30).abs() < 1e-4);
                assert!(
                    dir_local_xz[0].abs() < 1e-3 && (dir_local_xz[1] - (-1.0)).abs() < 1e-3,
                    "world -X push on +X-facing NPC maps to local -Z: {dir_local_xz:?}"
                );
            }
            other => panic!("expected ShoveRecoil, got {other:?}"),
        }
        assert!(matches!(
            action_choreography_from_behavior(
                &NpcBehaviorCue { action_cue: NpcActionCue::SmokePuff, smoke_phase: 0.46, ..Default::default() },
                Quat::IDENTITY,
                2.0,
            ),
            ActionChoreography::SmokePuffIdle { phase } if (phase - 0.46).abs() < 1e-4
        ));
        assert!(matches!(
            action_choreography_from_behavior(
                &NpcBehaviorCue { action_cue: NpcActionCue::BrandishThreat, ..Default::default() },
                Quat::IDENTITY,
                2.0,
            ),
            ActionChoreography::BrawlGuard { .. }
        ));
        assert!(matches!(
            action_choreography_from_behavior(
                &NpcBehaviorCue { action_cue: NpcActionCue::PanicCower, action_phase: 0.5, ..Default::default() },
                Quat::IDENTITY,
                2.0,
            ),
            ActionChoreography::CrouchTakeCover { .. }
        ));
        for prop_cue in [NpcActionCue::None, NpcActionCue::CoffeeSip, NpcActionCue::CartPush, NpcActionCue::FilmPhone] {
            assert_eq!(
                action_choreography_from_behavior(
                    &NpcBehaviorCue { action_cue: prop_cue, ..Default::default() },
                    Quat::IDENTITY,
                    2.0,
                ),
                ActionChoreography::None
            );
        }

        // 2. Bit-exact OFF-parity on `FacialInput::from_rich` + `FacialController` + `LivePosePool`
        //    even with every new Wave 2 `NpcBehaviorCue` field populated!
        let agent = GpuAgent { pos: [0.0, 0.0, 0.0], model: 0, rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, ..Default::default() };
        let rich_plain = NpcRichState {
            citizen_id: 9101,
            expression: eo_sim::output::ExpressionIntent { speaking: 0.80, ..Default::default() },
            ..Default::default()
        };
        let rich_story_cued = NpcRichState {
            citizen_id: 9101,
            expression: eo_sim::output::ExpressionIntent { speaking: 0.80, ..Default::default() },
            behavior: NpcBehaviorCue {
                action_cue: NpcActionCue::HandsUpSurrender,
                action_phase: 0.45,
                action_dir_xz: [0.0, -1.0],
                fear_terror: 0.94,
                shove_pain: 0.82,
                mouth_open_ao: 0.85,
                is_unhoused: true,
                smoke_phase: 0.46,
                ..Default::default()
            },
            ..Default::default()
        };

        let fi_off_plain = FacialInput::from_rich(&rich_plain, 1.0, dt, None, 12.5, 0.0);
        let fi_off_cued = FacialInput::from_rich(&rich_story_cued, 1.0, dt, None, 12.5, 0.0);
        assert_eq!(fi_off_cued.fear_terror, 0.0, "OFF parity: fear_terror must stay 0.0");
        assert_eq!(fi_off_cued.shove_pain, 0.0, "OFF parity: shove_pain must stay 0.0");
        let mut fc_a = FacialController::default();
        let mut fc_b = FacialController::default();
        let fo_a = fc_a.step(&fi_off_plain);
        let fo_b = fc_b.step(&fi_off_cued);
        assert_eq!(fo_a.weights, fo_b.weights, "OFF parity: FacialController weights bit-exact");
        assert_eq!(fo_a.flush, fo_b.flush, "OFF parity: FacialController flush bit-exact");
        assert_eq!(fo_a.mouth_open_ao, 0.0, "OFF parity: mouth_open_ao must be 0.0 when live motion is off");
        assert_eq!(fo_b.mouth_open_ao, 0.0, "OFF parity: cued mouth_open_ao must be 0.0 when live motion is off");

        let req_plain = LiveHeroRequest {
            citizen_key: 9101,
            agent_index: 0,
            agent: &agent,
            rich: Some(&rich_plain),
            region_origin: [0.0, 0.0],
            dist_to_cam: 2.5,
            seated_wheel_local: None,
            seated_steer_rad: 0.0,
            ev100: 12.5,
            cold_fog: 0.0,
            rain_wetness: 0.0,
            wind_world: Vec3::ZERO,
            emit_strands: false,
            pose_override: None,
        };
        let req_cued = LiveHeroRequest { rich: Some(&rich_story_cued), ..req_plain };
        let mut pool_a = LivePosePool::new(8);
        let mut pool_b = LivePosePool::new(8);
        let (out_a, _) = pool_a.evaluate(&lib, &[req_plain], 1.0, |_, _| 0.0);
        let (out_b, _) = pool_b.evaluate(&lib, &[req_cued], 1.0, |_, _| 0.0);
        assert_eq!(out_a.live_bones, out_b.live_bones, "OFF parity: live_bones bit-exact with NpcActionCue");
        assert_eq!(out_a.morph_weights, out_b.morph_weights, "OFF parity: morph_weights bit-exact with NpcActionCue");
        assert_eq!(out_a.instances, out_b.instances, "OFF parity: HeroInstanceData bit-exact with NpcActionCue");

        // 3. Turn live motion ON: verify `FacialInput::from_rich` fear_terror & shove_pain directly.
        npc_live_motion::set_enabled(true);

        let rich_fear_only = NpcRichState {
            citizen_id: 9102,
            behavior: NpcBehaviorCue { fear_terror: 0.92, ..Default::default() },
            ..Default::default()
        };
        let fi_fear = FacialInput::from_rich(&rich_fear_only, 1.0, dt, None, 13.0, 0.0);
        assert!((fi_fear.fear_terror - 0.92).abs() < 1e-4);
        assert_eq!(fi_fear.shove_pain, 0.0);
        let mut fc_fear = FacialController::default();
        let fo_fear = fc_fear.step(&fi_fear);
        assert!(fo_fear.weights[AK_EYE_WIDE_L] > 0.72 && fo_fear.weights[AK_BROW_INNER_UP] > 0.72);
        assert!(fo_fear.flush < -0.15, "from_rich fear_terror drives negative pallor flush: {}", fo_fear.flush);
        assert!(fo_fear.mouth_open_ao > 0.14, "from_rich fear_terror drives mouth_open_ao: {}", fo_fear.mouth_open_ao);

        let rich_pain_only = NpcRichState {
            citizen_id: 9103,
            behavior: NpcBehaviorCue { shove_pain: 0.90, ..Default::default() },
            ..Default::default()
        };
        let fi_pain = FacialInput::from_rich(&rich_pain_only, 1.0, dt, None, 13.0, 0.0);
        assert!((fi_pain.shove_pain - 0.90).abs() < 1e-4);
        let mut fc_pain = FacialController::default();
        let fo_pain = fc_pain.step(&fi_pain);
        assert!(fo_pain.weights[AK_EYE_SQUINT_L] > 0.65 && fo_pain.weights[AK_BROW_DOWN_L] > 0.60);
        assert!(fo_pain.mouth_open_ao > 0.18, "from_rich shove_pain drives grimace mouth_open_ao: {}", fo_pain.mouth_open_ao);

        // 4. End-to-end `NpcActionCue` -> `LivePosePool` -> `ActionChoreography` for all 9 key cues!
        let run_cue = |key: u64, beh: NpcBehaviorCue, steps: usize| -> (eo_agents::HeroFrameOutput, eo_agents::pose_pool::EvaluatedHero, Vec<NpcPoseTelemetry>) {
            let mut pool = LivePosePool::new(8);
            let rich = NpcRichState { citizen_id: key as u32, behavior: beh, ..Default::default() };
            let req = LiveHeroRequest {
                citizen_key: key,
                agent_index: 0,
                agent: &agent,
                rich: Some(&rich),
                region_origin: [0.0, 0.0],
                dist_to_cam: 2.5,
                seated_wheel_local: None,
                seated_steer_rad: 0.0,
                ev100: 12.5,
                cold_fog: 0.0,
                rain_wetness: 0.0,
                wind_world: Vec3::ZERO,
                emit_strands: false,
                pose_override: None,
            };
            let mut last_out = None;
            let mut last_ev = None;
            let mut tels = Vec::with_capacity(steps);
            for s in 0..steps {
                let t = 1.0 + s as f64 * dt as f64;
                let (out, evs) = pool.evaluate(&lib, &[req], t, |_, _| 0.0);
                if let Some(tel) = pool.last_live_motion_telemetry(key) {
                    tels.push(tel);
                }
                last_out = Some(out);
                last_ev = evs.into_iter().next();
            }
            (last_out.unwrap(), last_ev.unwrap(), tels)
        };

        // 4a. ShoveRecoil
        let (_out_shove, ev_shove, tels_shove) = run_cue(
            9201,
            NpcBehaviorCue {
                action_cue: NpcActionCue::ShoveRecoil,
                action_phase: 0.25,
                action_dir_xz: [0.0, -1.0],
                shove_pain: 0.90,
                ..Default::default()
            },
            30,
        );
        assert_strict_story_gates("pool_cue_shove_recoil", &tels_shove);
        assert!(ev_shove.facial.weights[AK_EYE_SQUINT_L] > 0.60, "ShoveRecoil pain squint");
        assert!(ev_shove.facial.mouth_open_ao > 0.15, "ShoveRecoil grimace mouth_open_ao");

        // 4b. BrawlStrike
        let (out_strike, ev_strike, tels_strike) = run_cue(
            9202,
            NpcBehaviorCue {
                action_cue: NpcActionCue::BrawlStrike,
                action_phase: 0.35,
                ..Default::default()
            },
            30,
        );
        assert_strict_story_gates("pool_cue_brawl_strike", &tels_strike);
        assert!(ev_strike.right_hand.wrist.z > 0.40, "BrawlStrike right punch forward: {}", ev_strike.right_hand.wrist.z);
        assert!(out_strike.instances[0].physiology[0] > 0.25, "BrawlStrike anger flush: {}", out_strike.instances[0].physiology[0]);

        // 4c. HandsUpSurrender
        let (out_surr, ev_surr, tels_surr) = run_cue(
            9203,
            NpcBehaviorCue {
                action_cue: NpcActionCue::HandsUpSurrender,
                fear_terror: 0.94,
                ..Default::default()
            },
            30,
        );
        assert_strict_story_gates("pool_cue_hands_up", &tels_surr);
        assert!(ev_surr.left_hand.wrist.y > 1.40 && ev_surr.right_hand.wrist.y > 1.40, "HandsUpSurrender wrists raised");
        assert!(ev_surr.facial.weights[AK_EYE_WIDE_L] > 0.70 && ev_surr.facial.weights[AK_BROW_INNER_UP] > 0.70);
        assert!(out_surr.instances[0].physiology[0] < -0.08, "HandsUpSurrender negative fear pallor: {}", out_surr.instances[0].physiology[0]);
        assert!(ev_surr.facial.mouth_open_ao > 0.14 && out_surr.morph_weights[AK_JAW_OPEN] >= ev_surr.facial.mouth_open_ao - 1e-5);

        // 4d. CrouchCover
        let (out_cov, ev_cov, tels_cov) = run_cue(
            9204,
            NpcBehaviorCue {
                action_cue: NpcActionCue::CrouchCover,
                action_phase: 0.50,
                fear_terror: 0.90,
                ..Default::default()
            },
            30,
        );
        assert_strict_story_gates("pool_cue_crouch_cover", &tels_cov);
        assert!(ev_cov.pelvis_world.y < 0.76, "CrouchCover drops pelvis: {}", ev_cov.pelvis_world.y);
        assert!(out_cov.instances[0].physiology[0] < -0.05, "CrouchCover fear pallor: {}", out_cov.instances[0].physiology[0]);

        // 4e. CarDoorStruggle
        let (_out_car, _ev_car, tels_car) = run_cue(
            9205,
            NpcBehaviorCue { action_cue: NpcActionCue::CarDoorStruggle, action_phase: 0.4, ..Default::default() },
            40,
        );
        assert_strict_story_gates("pool_cue_car_door_struggle", &tels_car);

        // 4f. Dial911
        let (_out_911, ev_911, tels_911) = run_cue(
            9206,
            NpcBehaviorCue { action_cue: NpcActionCue::Dial911, action_phase: 0.5, ..Default::default() },
            40,
        );
        assert_strict_story_gates("pool_cue_dial_911", &tels_911);
        assert!(ev_911.right_hand.wrist.y > 1.38, "Dial911 right hand raised to ear: {}", ev_911.right_hand.wrist.y);

        // 4g. WallLean
        let (_out_wall, _ev_wall, tels_wall) = run_cue(
            9207,
            NpcBehaviorCue { action_cue: NpcActionCue::WallLean, action_phase: 0.3, ..Default::default() },
            30,
        );
        assert_strict_story_gates("pool_cue_wall_lean", &tels_wall);

        // 4h. SmokePuff (low hold at smoke_phase=0.10 vs raised mouth inhale at smoke_phase=0.46)
        let (_out_sm_lo, ev_sm_lo, tels_sm_lo) = run_cue(
            9208,
            NpcBehaviorCue { action_cue: NpcActionCue::SmokePuff, smoke_phase: 0.10, ..Default::default() },
            25,
        );
        let (_out_sm_hi, ev_sm_hi, tels_sm_hi) = run_cue(
            9209,
            NpcBehaviorCue { action_cue: NpcActionCue::SmokePuff, smoke_phase: 0.46, ..Default::default() },
            25,
        );
        assert_strict_story_gates("pool_cue_smoke_hold", &tels_sm_lo);
        assert_strict_story_gates("pool_cue_smoke_inhale", &tels_sm_hi);
        assert!(
            ev_sm_hi.right_hand.wrist.y > ev_sm_lo.right_hand.wrist.y + 0.18,
            "SmokePuff smoke_phase raises right hand to mouth: lo={:.3} hi={:.3}",
            ev_sm_lo.right_hand.wrist.y,
            ev_sm_hi.right_hand.wrist.y,
        );

        // 4i. UnhousedSit
        let (_out_sit, ev_sit, tels_sit) = run_cue(
            9210,
            NpcBehaviorCue {
                action_cue: NpcActionCue::UnhousedSit,
                action_phase: 0.5,
                is_unhoused: true,
                ..Default::default()
            },
            30,
        );
        assert_strict_story_gates("pool_cue_unhoused_sit", &tels_sit);
        assert!(ev_sit.pelvis_world.y < 0.55, "UnhousedSit grounded seated pelvis: {}", ev_sit.pelvis_world.y);

        // 5. Explicit `LivePosePool::set_action_choreography` takes precedence over `rich.behavior.action_cue`!
        let mut pool_ov = LivePosePool::new(8);
        pool_ov.set_action_choreography(9211, ActionChoreography::HandsUpSurrender { tremble: 0.90 });
        let rich_sit = NpcRichState {
            citizen_id: 9211,
            behavior: NpcBehaviorCue { action_cue: NpcActionCue::UnhousedSit, ..Default::default() },
            ..Default::default()
        };
        let req_ov = LiveHeroRequest { citizen_key: 9211, rich: Some(&rich_sit), ..req_plain };
        let mut last_ov = None;
        for s in 0..25 {
            let (_o, evs) = pool_ov.evaluate(&lib, &[req_ov], 1.0 + s as f64 * dt as f64, |_, _| 0.0);
            last_ov = evs.into_iter().next();
        }
        let ev_ov = last_ov.unwrap();
        assert!(
            ev_ov.pelvis_world.y > 0.80 && ev_ov.right_hand.wrist.y > 1.40,
            "explicit set_action_choreography overrides rich.behavior.action_cue: pel={:.3} r_hand={:.3}",
            ev_ov.pelvis_world.y,
            ev_ov.right_hand.wrist.y,
        );
    }

    /// 23. Wave 2 `Feeder` Integration: non-hero crowd `Dial911`/`FilmPhone` -> `CLIP_PHONE`,
    ///     `HeroFrameOutput` fear pallor + mouth-cavity AO propagation, live-pool sociability
    ///     gesture asymmetry, and bit-exact OFF-parity across `Feeder`.
    #[test]
    fn npc_live_motion_feed_crowd_phone_cues_hero_pallor_mouth_ao_and_sociability() {
        let _lock = TOGGLE_LOCK.lock().unwrap();
        let _guard = LiveMotionGuard::set(false);
        let lib = make_synthetic_live_lib();
        let dt = 1.0f32 / 60.0;

        let build_frame = |with_cues: bool| Frame {
            time: 2.0,
            regions: vec![AgentBuffer {
                origin: [0.0, 0.0],
                walkers: vec![
                    // 0: Near-field hero terrified robbery victim (2.5 m from camera)
                    AgentInstance {
                        pos: [0.0, 0.0, 2.5],
                        heading: std::f32::consts::PI,
                        speed: 0.0,
                        anim: 0.0,
                        kind: KIND_WALKER_BASE,
                        flags: 0,
                        id: 5001,
                    },
                    // 1: Distant non-hero crowd witness dialing 911 (40 m from camera)
                    AgentInstance {
                        pos: [0.0, 0.0, 40.0],
                        heading: 0.0,
                        speed: 0.0,
                        anim: 0.0,
                        kind: KIND_WALKER_BASE,
                        flags: 0,
                        id: 5002,
                    },
                    // 2: Distant non-hero crowd bystander filming with phone (42 m from camera)
                    AgentInstance {
                        pos: [2.0, 0.0, 42.0],
                        heading: 0.0,
                        speed: 0.0,
                        anim: 0.0,
                        kind: KIND_WALKER_BASE,
                        flags: 0,
                        id: 5003,
                    },
                ],
                npc_rich: vec![
                    NpcRichState {
                        walker_id: 5001,
                        citizen_id: 9301,
                        behavior: if with_cues {
                            NpcBehaviorCue {
                                action_cue: NpcActionCue::HandsUpSurrender,
                                fear_terror: 0.94,
                                mouth_open_ao: 0.72,
                                ..Default::default()
                            }
                        } else {
                            NpcBehaviorCue::default()
                        },
                        ..Default::default()
                    },
                    NpcRichState {
                        walker_id: 5002,
                        citizen_id: 9302,
                        behavior: if with_cues {
                            NpcBehaviorCue { action_cue: NpcActionCue::Dial911, action_phase: 0.4, ..Default::default() }
                        } else {
                            NpcBehaviorCue::default()
                        },
                        ..Default::default()
                    },
                    NpcRichState {
                        walker_id: 5003,
                        citizen_id: 9303,
                        behavior: if with_cues {
                            NpcBehaviorCue { action_cue: NpcActionCue::FilmPhone, action_phase: 0.6, ..Default::default() }
                        } else {
                            NpcBehaviorCue::default()
                        },
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        let make_feeder = || {
            let mut f = Feeder::new(Arc::clone(&lib), Ground::Flat, None, 11).unwrap();
            f.hero = FeedHeroConfig { live_pose: true, max_live_slots: 16, live_radius_m: 12.0, ..Default::default() };
            f.context = FeedContext { cam_pos: [0.0, 1.6, 0.0], ev100: 12.5, rain_wetness: 0.0, ..Default::default() };
            f
        };

        // 1. OFF-PARITY: with npc_live_motion OFF, Dial911/FilmPhone/HandsUpSurrender are bit-exact baseline!
        let f_plain_frame = build_frame(false);
        let f_cued_frame = build_frame(true);
        let mut f_off_plain = make_feeder();
        let mut f_off_cued = make_feeder();
        let (mut a_plain, mut a_cued) = (vec![], vec![]);
        f_off_plain.build(&f_plain_frame, &mut a_plain);
        f_off_cued.build(&f_cued_frame, &mut a_cued);
        assert_eq!(a_plain, a_cued, "OFF parity: GpuAgent output bit-exact for hero & crowd cues");
        assert_eq!(a_cued[1].clip, CLIP_IDLE, "OFF parity: Dial911 crowd walker stays CLIP_IDLE");
        assert_eq!(a_cued[2].clip, CLIP_IDLE, "OFF parity: FilmPhone crowd walker stays CLIP_IDLE");
        assert_eq!(f_off_plain.hero_output.live_bones, f_off_cued.hero_output.live_bones);
        assert_eq!(f_off_plain.hero_output.morph_weights, f_off_cued.hero_output.morph_weights);
        assert_eq!(f_off_plain.hero_output.instances, f_off_cued.hero_output.instances);

        // 2. ON: crowd Dial911 & FilmPhone map to CLIP_PHONE, and hero HeroFrameOutput carries
        //    signed fear pallor (`physiology[0] < 0`) + mouth-cavity AO (`morph_weights[AK_JAW_OPEN]`).
        npc_live_motion::set_enabled(true);
        let mut f_on = make_feeder();
        let mut a_on = vec![];
        f_on.build(&f_cued_frame, &mut a_on);
        assert_eq!(a_on.len(), 3);
        assert_eq!(a_on[1].clip, CLIP_PHONE, "ON: non-hero Dial911 crowd walker maps to CLIP_PHONE");
        assert_eq!(a_on[2].clip, CLIP_PHONE, "ON: non-hero FilmPhone crowd walker maps to CLIP_PHONE");
        assert_eq!(f_on.hero_output.instances.len(), 1, "only near-field walker promoted to hero");
        let hero_inst = f_on.hero_output.instances[0];
        assert!(
            hero_inst.physiology[0] < -0.08,
            "ON: HeroFrameOutput physiology[0] carries negative fear pallor: {}",
            hero_inst.physiology[0],
        );
        assert!(
            f_on.hero_output.morph_weights[AK_JAW_OPEN] > 0.14,
            "ON: HeroFrameOutput morph_weights[AK_JAW_OPEN] carries fear/open-mouth AO: {}",
            f_on.hero_output.morph_weights[AK_JAW_OPEN],
        );

        // 3. LivePosePool personality_sociability wiring: two distinct conversing citizens produce
        //    asymmetric hand-gesture spans in the live pool without manual sociability overrides.
        let tl = SpeechVisemeTimeline::from_text("Wait—did you see what just happened on Market Street?!", 1.0, 0.0, 0.35, 0.20);
        let agent = GpuAgent { pos: [0.0, 0.0, 0.0], model: 0, rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, ..Default::default() };
        let measure_live_span = |cid: u32| -> f32 {
            let mut pool = LivePosePool::new(8);
            let rich = NpcRichState {
                citizen_id: cid,
                social_state: SocialState::ChatTalk,
                valence: 0.35,
                arousal: 0.55,
                behavior: NpcBehaviorCue {
                    is_speaking: true,
                    speaking_emphasis: 0.85,
                    conversation_partner_pos: [0.0, 1.60, 1.4],
                    ..Default::default()
                },
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: u64::from(cid),
                agent_index: 0,
                agent: &agent,
                rich: Some(&rich),
                region_origin: [0.0, 0.0],
                dist_to_cam: 2.5,
                seated_wheel_local: None,
                seated_steer_rad: 0.0,
                ev100: 12.5,
                cold_fog: 0.0,
                rain_wetness: 0.0,
                wind_world: Vec3::ZERO,
                emit_strands: false,
                pose_override: None,
            };
            let mut mn = Vec3::splat(f32::MAX);
            let mut mx = Vec3::splat(f32::MIN);
            for s in 0..120 {
                let t = 1.0 + s as f64 * dt as f64;
                let sv = tl.sample(((s as f32) * dt) % (tl.duration_s() + 0.05));
                pool.set_speech_viseme(u64::from(cid), sv);
                let (_out, evs) = pool.evaluate(&lib, &[req], t, |_, _| 0.0);
                if s >= 15 {
                    let p = evs[0].right_hand.wrist;
                    mn = mn.min(p);
                    mx = mx.max(p);
                }
            }
            (mx - mn).length()
        };
        let low_soc_cid = (9400u32..9600)
            .find(|&cid| eo_sim::social::Personality::for_citizen(cid, 0).sociability < 0.12)
            .expect("find low-sociability citizen");
        let high_soc_cid = (9400u32..9600)
            .find(|&cid| eo_sim::social::Personality::for_citizen(cid, 0).sociability > 0.88)
            .expect("find high-sociability citizen");
        let span_low = measure_live_span(low_soc_cid);
        let span_high = measure_live_span(high_soc_cid);
        assert!(
            span_low > 0.04 && span_high > 0.04 && (span_high - span_low).abs() > 0.015,
            "LivePosePool personality_sociability yields asymmetric gesture spans: low({low_soc_cid})={span_low:.4} m high({high_soc_cid})={span_high:.4} m"
        );
    }
}
