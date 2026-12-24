//! `--fence-boards-vary`: the boards of a wooden fence differ as much as they do in photographs.
//!
//! The rear yards' fences (`--yard-detail`, props_yards.wgsl `pr_fence`) gave every board a shade
//! within 15 % of the next one and every joint the same dark line. On nine photographs of old
//! board fences (150 boards, 85 joints, 2026-12-24) a board's mean luminance over its fence's lies
//! between 0.79 and 1.21 (the 10th and the 90th of a hundred, half at 0.99), and a joint is 1.8,
//! 3.5 and 7.5 % of a board wide (10th, 50th, 90th). With the switch the shade's range is the one
//! that, times the weathered grey and the scan each board has already, gives those shares, round
//! the same mean as before; and each joint has one width, shared by the two boards beside it.
//! The photographs say nothing about colour, and none is known to be Californian.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--fence-boards-vary", "--no-fence-boards-vary"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `fence_boards_vary` in a running engine.
pub(crate) fn wanted() -> bool {
    crate::lab::toggle_bool("fence_boards_vary", on())
}

/// props_yards.wgsl with its `fb:` blocks for the switch or against it, the markers dropped.
pub(crate) fn select(yards: &str, on: bool) -> String {
    crate::props::marker_select(yards, "fb", on)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_boards_vary_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-fence-boards-vary", "--fence-boards-vary"].into_iter()));
        assert!(!requested(["--fence-boards-vary", "--no-fence-boards-vary"].into_iter()));
    }

    /// Off, the two lines are the ones the fence always had, and nothing else is in the text.
    #[test]
    fn without_the_switch_the_fences_text_is_as_it_was() {
        let file = crate::wgsl!("props_yards.wgsl");
        let (off, on) = (select(file, false), select(file, true));
        for text in [&off, &on] {
            assert!(!text.contains("// fb:"));
        }
        assert!(off.contains(
            "    let shade = mix(1.0, 0.82 + 0.3 * st_hash(vec2<f32>(bi, 13.0) + seed), detail);\n    let edge = max(1.0 - smoothstep(0.0, 0.06, fb), 1.0 - smoothstep(1.0, 0.94, fb));\n    var alb = tone * shade"
        ));
        assert!(!off.contains("pr_fence_joint") && on.contains("fn pr_fence_joint"));
        // but for the blocks both are the same lines
        let blocks = file.lines().filter(|l| l.trim().starts_with("// fb:")).count();
        assert_eq!(blocks, 5);
    }

    /// The shares the photographs gave, from the shader's own numbers: 4,000 boards' shade times
    /// the weathered grey each has (the scan's own share is under 1 %), and as many joints.
    #[test]
    fn the_boards_and_joints_spread_as_in_the_photographs() {
        let text = select(crate::wgsl!("props_yards.wgsl"), true);
        assert!(text.contains("0.737 + 0.466 * st_hash(") && text.contains("return 0.015 + 0.075 * h * h;"));
        // evenly spread draws stand for the hashes: two sets whose steps do not fall together
        let n = 4000;
        let even = |i: usize, step: f64| (i as f64 * step + 0.5 / n as f64).fract();
        let lum = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let (cedar, silver) = (lum([0.144, 0.093, 0.061]), lum([0.205, 0.181, 0.150]));
        let board = |lo: f64, span: f64| {
            let mut v: Vec<f64> = (0..n)
                .map(|i| {
                    let grey = 0.35 + 0.45 * even(i, 0.754_877_666) + 0.12;
                    (cedar + (silver - cedar) * grey) * (lo + span * even(i, 0.569_840_291))
                })
                .collect();
            let mean = v.iter().sum::<f64>() / n as f64;
            v.sort_by(f64::total_cmp);
            (mean, [0.1, 0.5, 0.9].map(|q| v[(q * n as f64) as usize] / mean))
        };
        let ((was, old), (now, new)) = (board(0.82, 0.3), board(0.737, 0.466));
        assert!((now / was - 1.0).abs() < 0.01, "the fence as a whole keeps its brightness: {was} {now}");
        for (got, photo) in new.iter().zip([0.79, 0.99, 1.21]) {
            assert!((got - photo).abs() < 0.025, "{new:?}");
        }
        assert!(old[0] > 0.83 && old[2] < 1.18, "{old:?}");
        let joint = |q: f64| 0.015 + 0.075 * q * q;
        for (q, photo) in [(0.1, 0.018), (0.5, 0.035), (0.9, 0.075)] {
            assert!((joint(q) - photo).abs() < 0.003, "{q}: {}", joint(q));
        }
    }
}
