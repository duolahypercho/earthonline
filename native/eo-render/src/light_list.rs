//! The two rules that keep the frame's light list from stepping (sky_lights.wgsl
//! `lt_push` and `lights_rank`), mirrored on the CPU so a test can hold them.

/// Lights within this of the eye keep their places.
pub const NEAR_M: f32 = 80.0;
/// The places kept for them.
pub const NEAR_KEEP: u32 = 256;
/// A list longer than this that comes out empty is held for one frame.
pub const HOLD_OVER: u32 = 16;

/// `lt_push` over the lights' distances in arrival order: those stored.
pub fn admit(distances: &[f32], cap: u32) -> Vec<usize> {
    let (mut far, mut count) = (0u32, 0u32);
    let mut kept = Vec::new();
    for (i, &d) in distances.iter().enumerate() {
        if d > NEAR_M {
            far += 1;
            if far > cap - NEAR_KEEP {
                continue;
            }
        }
        if count < cap {
            kept.push(i);
        }
        count += 1;
    }
    kept
}

pub const SWITCHES: [&str; 2] = ["--stable-light-list", "--no-stable-light-list"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// On unless `--no-stable-light-list` or lab toggle `stable_lights` 0 (at start-up).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let launched = *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_none_or(|a| a == SWITCHES[0]));
    crate::lab::toggle_bool("stable_lights", launched)
}

/// sky_lights.wgsl with the rule in or out.
pub fn source(wgsl: &str) -> std::borrow::Cow<'_, str> {
    if on() {
        wgsl.into()
    } else {
        wgsl.replace("const LT_STABLE: bool = true;", "const LT_STABLE: bool = false;").into()
    }
}

pub const BINS: usize = 64;
const BINS_PER_OCTAVE: f32 = 6.0;
const BIN_FROM_M: f32 = 8.0;

/// `lt_reach_share`'s bin of a distance.
pub fn bin(d: f32) -> usize {
    ((d.max(BIN_FROM_M) / BIN_FROM_M).log2() * BINS_PER_OCTAVE).clamp(0.0, (BINS - 1) as f32) as usize
}

/// `lt_reach_update`: the next reach (0: all) from a frame's bins and the last reach.
pub fn reach(hist: &[u32; BINS], cap: u32, was: f32) -> f32 {
    let (mut cum, mut target) = (0u32, 65536.0f32);
    for (b, &v) in hist.iter().enumerate() {
        if cum + v > cap {
            target = BIN_FROM_M * ((b as f32 + (cap - cum) as f32 / v as f32) / BINS_PER_OCTAVE).exp2();
            break;
        }
        cum += v;
    }
    let prev = if was > 0.0 { was } else { 65536.0 };
    let next = if target < prev { target } else { target.min(prev * 1.02 + 0.5) };
    if next >= 65000.0 { 0.0 } else { next }
}

/// One stable gather over lights at `distances` in arrival `order`: the kept ones with their share,
/// and the reach for the next frame.
pub fn gather(distances: &[f32], order: &[usize], reach_m: f32, cap: u32, margin: u32) -> (Vec<(usize, f32)>, f32) {
    let mut hist = [0u32; BINS];
    let mut kept = Vec::new();
    for &i in order {
        let d = distances[i];
        hist[bin(d)] += 1;
        let share = if reach_m > 0.0 {
            let t = ((d - 0.85 * reach_m) / (0.15 * reach_m)).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        } else {
            1.0
        };
        if share > 0.0 && kept.len() < cap as usize {
            kept.push((i, share));
        }
    }
    (kept, reach(&hist, cap - margin, reach_m))
}

/// `lights_rank`'s word 3: (hold this frame's cells, the word for the next).
pub fn hold(count: u32, last: u32) -> (bool, u32) {
    let h = count == 0 && last != u32::MAX && last > HOLD_OVER;
    (h, if h { u32::MAX } else { count })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_list_keeps_every_near_light_past_the_cap() {
        // 3,000 far lights arrive before 200 near ones (shops and headlights come last)
        let mut d = vec![150.0; 3000];
        d.extend(std::iter::repeat_n(20.0, 200));
        let kept = admit(&d, 1024);
        assert_eq!(kept.iter().filter(|&&i| d[i] < NEAR_M).count(), 200);
        assert_eq!(kept.len(), 768 + 200);
        // under the cap nothing changes
        assert_eq!(admit(&[150.0; 700], 1024).len(), 700);
    }

    /// Shuffled arrival, the same list: 3,000 lights for 1,024 places.
    #[test]
    fn light_list_does_not_depend_on_arrival_order() {
        let d: Vec<f32> = (0..3000).map(|i| 5.0 + ((i * 7919) % 3000) as f32 * 0.3).collect();
        let forward: Vec<usize> = (0..d.len()).collect();
        let mut shuffled = forward.clone();
        shuffled.sort_by_key(|i| (i * 2_654_435_761) % 3001);
        let (mut a_reach, mut b_reach) = (0.0, 0.0);
        let mut last = Vec::new();
        for frame in 0..8 {
            let (a, ar) = gather(&d, &forward, a_reach, 1024, 64);
            let (b, br) = gather(&d, &shuffled, b_reach, 1024, 64);
            assert_eq!(ar, br, "{frame}");
            (a_reach, b_reach) = (ar, br);
            if frame > 0 {
                let set = |v: &[(usize, f32)]| {
                    let mut v: Vec<(usize, u32)> = v.iter().map(|&(i, s)| (i, s.to_bits())).collect();
                    v.sort_unstable();
                    v
                };
                assert_eq!(set(&a), set(&b), "{frame}");
                assert!(a.len() <= 960 + 30 && a.len() > 600, "{}", a.len());
                if frame > 1 {
                    assert_eq!(set(&a), last, "a still camera holds its list");
                }
                last = set(&a);
                // every light well inside the reach is in
                assert!(d.iter().enumerate().all(|(i, &m)| m >= 0.85 * a_reach || a.iter().any(|&(k, s)| k == i && s == 1.0)));
            }
        }
        // under the cap nothing is left out
        assert_eq!(gather(&d[..700], &forward[..700], 0.0, 1024, 64).1, 0.0);
    }

    #[test]
    fn light_list_holds_one_empty_frame_only() {
        let (h, word) = hold(300, 0);
        assert!(!h && word == 300);
        let (h, word) = hold(0, word);
        assert!(h, "the dropout frame keeps the last list");
        assert_eq!(hold(0, word), (false, 0), "a street that stays dark goes dark");
        assert_eq!(hold(0, 12), (false, 0), "a few lights may all leave");
    }

    #[test]
    fn light_list_numbers_are_the_shaders() {
        let s = include_str!("sky_lights.wgsl");
        for line in [format!("const LT_NEAR_M: f32 = {NEAR_M:.1};"), format!("const LT_NEAR_KEEP: u32 = {NEAR_KEEP}u;"), format!("const LT_HOLD_OVER: u32 = {HOLD_OVER}u;")] {
            assert!(s.contains(&line), "{line}");
        }
        for line in ["const LT_BINS: u32 = 64u;", "const LT_BINS_PER_OCTAVE: f32 = 6.0;", "const LT_BIN_FROM_M: f32 = 8.0;", "const LT_STABLE: bool = true;"] {
            assert!(s.contains(line), "{line}");
        }
    }
}

#[cfg(test)]
mod road_coat_tests {
    /// The road's polish coat (on below 30 degrees of depression) must not pick the road's own
    /// reflection: that stepped the whole road, a ring round the camera.
    #[test]
    fn road_coat_never_picks_the_roads_own_lookups() {
        let s = include_str!("look_light.wgsl");
        assert!(s.contains("let base_coat = coat_on && s.env != ENV_ASPHALT && s.env != ENV_SIDEWALK;"));
        for at in ["glass, coat_on, sky_streak_w", "sky_coat_rough, coat_on", "lk_no_contact_shadow), coat_on"] {
            assert!(!s.contains(at), "{at}: the base picks by the coat's presence again");
        }
    }
}
