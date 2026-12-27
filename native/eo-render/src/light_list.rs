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
