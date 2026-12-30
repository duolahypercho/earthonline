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
pub fn selected(args: impl Iterator<Item = impl AsRef<str>>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_none_or(|a| a.as_ref() == SWITCHES[0])
}

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let launched = *ON.get_or_init(|| selected(std::env::args()));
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

/// The two streak passes' and the tile list's cut: `cap` of the lights' brightnesses, whole bins
/// of half a stop and then whole 32nds of the cut bin. What is kept depends on brightness alone.
pub fn ranked(q: &[f32], order: &[usize], cap: usize) -> Vec<usize> {
    let qmax = q.iter().copied().fold(0.0f32, f32::max);
    let at = |v: f32| {
        let s = (qmax / v).log2().max(0.0) * 2.0;
        ((s as usize).min(31), ((s.fract() * 32.0) as usize).min(31))
    };
    let (mut bins, mut subs) = ([0usize; 32], [0usize; 32]);
    order.iter().filter(|&&i| q[i] > 0.0).for_each(|&i| bins[at(q[i]).0] += 1);
    let (mut cum, mut cut) = (0, 32);
    for (b, &v) in bins.iter().enumerate() {
        if cum + v > cap {
            cut = b;
            break;
        }
        cum += v;
    }
    order.iter().filter(|&&i| q[i] > 0.0 && at(q[i]).0 == cut).for_each(|&i| subs[at(q[i]).1] += 1);
    let mut sub = 0;
    for (k, &v) in subs.iter().enumerate() {
        if cum + v > cap {
            break;
        }
        cum += v;
        sub = k + 1;
    }
    order.iter().copied().filter(|&i| q[i] > 0.0 && { let (b, s) = at(q[i]); b < cut || (b == cut && s < sub) }).collect()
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

    /// The wet streaks (48), the car streaks and a ReSTIR tile (64): shuffled arrival, the same
    /// lights, the brightest, and the list nearly full.
    #[test]
    fn the_ranked_lists_do_not_depend_on_arrival_order() {
        let q: Vec<f32> = (0..900).map(|i| 0.01 + ((i * 7919) % 900) as f32 * 0.013).collect();
        let forward: Vec<usize> = (0..q.len()).collect();
        let mut shuffled = forward.clone();
        shuffled.sort_by_key(|i| (i * 2_654_435_761) % 911);
        for cap in [48usize, 64, 24] {
            let sorted = |mut v: Vec<usize>| {
                v.sort_unstable();
                v
            };
            let a = sorted(ranked(&q, &forward, cap));
            assert_eq!(a, sorted(ranked(&q, &shuffled, cap)));
            assert!(a.len() <= cap && a.len() * 4 >= cap * 3, "{cap} {}", a.len());
            let least = a.iter().map(|&i| q[i]).fold(f32::MAX, f32::min);
            assert!((0..q.len()).all(|i| q[i] <= least || a.contains(&i)), "the brightest");
        }
        assert_eq!(ranked(&q[..20], &forward[..20], 48).len(), 20);
        for (file, part) in [("streaks", include_str!("sky_streaks.wgsl")), ("cars", include_str!("sky_lamp_streaks.wgsl")), ("tile", include_str!("restir_di.wgsl"))] {
            assert!(["sub_cut", "rdi_tile_cut"].iter().any(|s| part.contains(s)), "{file}");
        }
        assert!(include_str!("light_shadow.wgsl").contains("if (d >= LS_CAND_NEAR_M) { return; }"));
    }

    /// A lamp the full list leaves out keeps its ground: the lamp's share and the far pool's sum
    /// to one at every distance about the reach.
    #[test]
    fn the_far_pool_starts_where_the_lists_reach_ends() {
        let reach = 180.0f32;
        for i in 0..200 {
            let d = 100.0 + i as f32 * 0.6;
            let lamp = gather(&[d], &[0], reach, 4, 0).0.first().map_or(0.0, |v| v.1);
            let t = ((d - 0.85 * reach) / (0.15 * reach)).clamp(0.0, 1.0);
            assert!((lamp + t * t * (3.0 - 2.0 * t) - 1.0).abs() < 1e-5, "{d}");
        }
        assert!(include_str!("look_light.wgsl").contains("w = max(w, smoothstep(0.85 * reach, reach, distance(world, skyu.eye.xyz)));"));
    }

    /// A street at night: pole lamps 30 to 45 m apart both sides, parked cars and lit windows,
    /// more lights at a shared tile edge than a tile holds. Each tile keeps the brightest
    /// `CLUSTER_CAP` for itself, so a lamp one tile drops and its neighbour keeps gives under 2 %
    /// of the light on their edge.
    #[test]
    fn neighbouring_tiles_agree_on_every_lamp_that_shows() {
        let cap = crate::sky::CLUSTER_CAP as usize;
        let mut lights = Vec::new();
        let mut at = -150.0f32;
        for i in 0..10 {
            at += 30.0 + 15.0 * ((i * 7) % 10) as f32 / 10.0;
            lights.push(([at, 8.0, -7.0], 1900.0f32));
            lights.push(([at + 16.0, 8.0, 7.0], 1900.0));
        }
        lights.extend((0..90).map(|i| ([-40.0 + i as f32 * 0.9, 3.0 + 3.0 * (i % 3) as f32, if i % 2 == 0 { -11.0 } else { 11.0 }], 25.0)));
        lights.extend((0..12).map(|i| ([-20.0 + i as f32 * 5.5, 0.7, 4.0], 40.0)));
        let power = |l: &([f32; 3], f32), p: [f32; 3]| l.1 / (0..3).map(|k| (l.0[k] - p[k]).powi(2)).sum::<f32>().max(0.04);
        for e in 0..60 {
            let edge = -30.0 + e as f32;
            // the two tiles' middles, 2 m either side of the edge
            let keep = |mid: f32| {
                let mut v: Vec<usize> = (0..lights.len()).collect();
                v.sort_by(|&a, &b| power(&lights[b], [mid, 0.0, 0.0]).total_cmp(&power(&lights[a], [mid, 0.0, 0.0])));
                v.truncate(cap);
                v
            };
            let (a, b) = (keep(edge - 2.0), keep(edge + 2.0));
            let total: f32 = lights.iter().map(|l| power(l, [edge, 0.0, 0.0])).sum();
            for i in 0..lights.len() {
                if a.contains(&i) != b.contains(&i) {
                    let share = power(&lights[i], [edge, 0.0, 0.0]) / total;
                    assert!(share < 0.02, "edge {edge}: light {i} gives {share}");
                }
            }
        }
        assert!(include_str!("sky_lights.wgsl").contains(&format!("const LT_CAP: u32 = {cap}u;")));
        assert!(include_str!("restir_di.wgsl").contains("rdi_tile_step(li, tile_mid) < sub_cut"));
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
