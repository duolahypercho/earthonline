//! (`--whole-panes`, on with `--window-joinery`; `--no-whole-panes`; lab toggle `whole_panes`) A window's
//! glass is one smooth sheet, with no joint where no bar stands.
//!
//! The pane model (look_common.wgsl `glass_pane_slope`) tilts every pane a little on its own, so a street's
//! reflection breaks at the bars between them, as it does in life. The city's shader does not know where a
//! kit window's bars are, and cut the glass by its size instead, in cells of about 1.25 x 1.7 m. Measured on
//! 7,533 windows of 40 tiles, against the bars that stand in front of their glass: 32 % were cut where no
//! bar stands. The rule by which the joinery draws a far window's bars finds the real uprights in a quarter
//! of the homes' windows over 1.35 m. In the saved SoMa frame 224 of 233 panes had such a step, up to 9
//! mrad: a mirrored line broke by a foot at 20 m.
//!
//! Two more faults had the same place. A window's size is kept to 1/8 m, so the corner a pane drew its
//! numbers by crept up to 6 cm across it, and where it crossed a cell's edge the pane changed them. And the
//! roller wave of heat-treated glass was on every home's sash, and past 22 m turned rows of pixels back over
//! each other: a mirrored edge came out as a comb.
//!
//! Now a pane's numbers change from window to window and never in a step inside one. A tower's own grid
//! (`--tower-glass`) was measured from its bars, so its joints stay, and so do an authored building's.
//! The code is whole_panes.wgsl. The mirror's shared rays (rt_reflect.wgsl `rr_share_base`) go with it.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--whole-panes", "--no-whole-panes"];

pub fn asked(args: &[String]) -> bool {
    let last = |names: [&str; 2]| args.iter().rev().find(|a| names.contains(&a.as_str())).map(|a| a == names[0]);
    last(SWITCHES).or_else(|| last(crate::window_joinery::SWITCHES)).unwrap_or(false)
}

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(on) = HERE.get() {
        return on;
    }
    let on = *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("whole_panes", on)
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds.
    static HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The switch's code (rooms.rs `wgsl_constants`), nothing without it.
pub(crate) fn wgsl() -> String {
    if on() { crate::shader_src::live_wgsl!("whole_panes.wgsl").to_string() } else { String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures, sf_select, with_shader_features};
    use crate::wgsl_cpu::{Shader, V};
    use glam::{Vec2, Vec2Swizzles, Vec3};

    fn with<T>(on: bool, f: impl FnOnce() -> T) -> T {
        HERE.set(Some(on));
        let out = f();
        HERE.set(None);
        out
    }

    #[test]
    fn it_comes_with_the_joinery_and_the_last_switch_wins() {
        let a = |s: &[&str]| asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--whole-panes"]) && a(&["--window-joinery"]) && !a(&["--no-window-joinery"]));
        assert!(!a(&["--window-joinery", "--no-whole-panes"]) && !a(&["--no-whole-panes", "--window-joinery"]));
        assert!(a(&["--no-whole-panes", "--whole-panes"]));
    }

    /// Both forms build, and a shader holds one of them.
    #[test]
    fn both_forms_build() {
        for hybrid_rooms in [false, true] {
            let f = ShaderFeatures { hybrid_rooms, pane_grid: true, ..ShaderFeatures::ALL };
            for on in [false, true] {
                let src = with(on, || with_shader_features(f, look::city_shader_source));
                crate::cache_visibility_test::validate(&src);
                assert_eq!(src.matches("fn wp_pane(").count(), usize::from(on));
                assert_eq!(src.matches("whole = wp_pane(").count(), usize::from(on));
            }
        }
    }

    /// The pane's normal as the city's shader works it out, by itself.
    fn pane(on: bool) -> Shader {
        let src = with(on, || {
            let f = ShaderFeatures { pane_grid: true, window_glass: false, ..ShaderFeatures::ALL };
            let (rooms, common) = with_shader_features(f, || (sf_select(crate::wgsl!("rooms.wgsl")), sf_select(crate::wgsl!("look_common.wgsl"))));
            let func = |text: &str, name: &str| {
                let a = text.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no {name}"));
                text[a..a + text[a..].find("\n}\n").unwrap() + 3].to_string()
            };
            let line = |text: &str, starts: &str| text.lines().find(|l| l.starts_with(starts)).unwrap_or_else(|| panic!("no {starts}")).to_string() + "\n";
            let mut s = String::from(
                "struct Frame { cam_pos: vec4<f32> };\nstruct Look { rooms_work: vec4<f32> };\nstruct Tw { found: bool, at: vec2<f32>, pane: vec2<f32> };\n\
                 @group(0) @binding(0) var<uniform> frame: Frame;\n@group(0) @binding(1) var<uniform> look: Look;\n\
                 var<private> tw: Tw;\nvar<private> fg_pane_var: vec2<f32>;\nconst RM_STEADY: bool = true;\nconst FG_ROUGH: f32 = 0.045;\n\
                 fn tw_find(glass: vec4<f32>, pos: vec3<f32>) { tw.found = false; }\n",
            );
            for k in ["GLASS_PANE_TILT", "GLASS_PANE_BOW", "GLASS_WAVE_SLOPE", "GLASS_WAVE_M", "GLASS_MAX_SLOPE"] {
                s += &line(&common, &format!("const {k}"));
            }
            s += &func(&common, "glass_pane_slope");
            // (`--wavy-glass`, off) `rm_pane_normal` names its constants
            for k in ["GW_ON", "GW_TILT", "GW_BEND"] {
                s += &line(&rooms, &format!("const {k}"));
            }
            for name in ["rm_draw", "rm_cell_draw", "rm_pane_draw", "rm_ss", "rm_pane_normal"] {
                s += &func(&rooms, name);
            }
            let joinery = crate::window_joinery::wgsl();
            for k in ["JN_RAIL_FROM", "JN_RAIL_AT"] {
                s += &line(&joinery, &format!("const {k}"));
            }
            s + &wgsl()
        });
        let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        s.store(&s.global("look"), V::L(vec![V::vec(&[0.0, 0.0009, 0.0, 0.0])]));
        s
    }

    /// A window in a wall: its lower corner, the wall's direction, its size, what it is glass of.
    struct Window {
        corner: Vec3,
        along: Vec3,
        size: Vec2,
        office: bool,
    }

    impl Window {
        fn random(r: &mut impl FnMut() -> f32, office: bool) -> Self {
            let turn = r() * std::f32::consts::TAU;
            Window {
                corner: Vec3::new(r() * 400.0 - 1500.0, 20.0 + r() * 30.0, r() * 400.0 + 2000.0),
                along: Vec3::new(turn.cos(), 0.0, turn.sin()),
                size: Vec2::new(0.5 + r() * 2.6, 0.7 + r() * 2.2),
                office,
            }
        }

        /// The slope (mrad) of its glass at `at` (0 to 1 over it), seen from `far` metres off: the frame's
        /// bytes as rooms.rs `bake` packs them, carried across the pane as the rasterizer does.
        fn slope(&self, s: &Shader, at: Vec2, far: f32) -> Vec2 {
            let steps = (self.size * 8.0).round();
            let share = ((self.size / (steps / 8.0)).min(Vec2::ONE) * 255.0).round() / 255.0;
            let out = Vec3::new(self.along.z, 0.0, -self.along.x);
            let pos = self.corner + self.along * (self.size.x * at.x) + Vec3::Y * (self.size.y * at.y);
            let eye = self.corner + self.along * (0.5 * self.size.x) + Vec3::Y * (0.5 * self.size.y) + out * far;
            s.store(&s.global("frame"), V::L(vec![V::vec(&eye.extend(1.0).to_array())]));
            let uv = share * at;
            let frame = V::vec(&[uv.x, uv.y, steps.x / 255.0, if self.office { -steps.y } else { steps.y } / 127.0]);
            let n = Vec3::from_slice(&s.call("rm_pane_normal", vec![frame, V::vec(&pos.to_array()), V::vec(&out.to_array())]).unwrap().floats());
            Vec2::new(n.dot(self.along), n.y) / n.dot(out) * 1000.0
        }

        /// The greatest change of slope over a centimetre of its glass, along it and up it.
        fn step(&self, s: &Shader) -> f32 {
            let mut worst = 0.0f32;
            for (axis, across) in [(Vec2::X, 0.3), (Vec2::Y, 0.35)] {
                let n = (self.size.dot(axis) * 100.0) as i32;
                let at = |k: i32| axis * (k as f32 / n as f32) + axis.yx() * across;
                let mut last = self.slope(s, at(0), 8.0);
                for k in 1..=n {
                    let now = self.slope(s, at(k), 8.0);
                    worst = worst.max(now.distance(last));
                    last = now;
                }
            }
            worst
        }
    }

    fn numbers() -> impl FnMut() -> f32 {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// No window's glass takes a step; before, a good part of them did.
    #[test]
    fn a_sheet_has_no_step_in_it() {
        let (old, new) = (pane(false), pane(true));
        let mut r = numbers();
        let (mut broken, mut worst) = (0, 0.0f32);
        let n = 60;
        for k in 0..n {
            let w = Window::random(&mut r, k % 4 == 0);
            broken += usize::from(w.step(&old) > 0.9);
            worst = worst.max(w.step(&new));
        }
        println!("windows with a step over 0.9 mrad: {broken} of {n} before; the greatest change over 1 cm now {worst:.2} mrad");
        assert!(broken * 4 > n, "the fault: {broken} of {n}");
        assert!(worst < 0.6, "{worst} mrad over a centimetre");
    }

    /// The windows still lean each its own way, by as much as before and about the wall's own plane.
    #[test]
    fn windows_still_differ_from_one_another() {
        let spread = |s: &Shader| {
            let mut r = numbers();
            let (mut sum, mut square, mut apart, n) = (Vec2::ZERO, 0.0, 0.0, 500);
            for _ in 0..n {
                let w = Window { size: Vec2::new(1.0, 1.0), ..Window::random(&mut r, false) };
                let next = Window { corner: w.corner + w.along * 1.6, ..w };
                let (a, b) = (w.slope(s, Vec2::splat(0.5), 8.0), next.slope(s, Vec2::splat(0.5), 8.0));
                sum += a;
                square += a.length_squared();
                apart += a.distance(b);
            }
            (sum / n as f32, (square / n as f32).sqrt(), apart / n as f32)
        };
        let ((_, before, apart_before), (mean, now, apart)) = (spread(&pane(false)), spread(&pane(true)));
        println!("lean {before:.2} mrad before, {now:.2} now; between neighbours {apart_before:.2} and {apart:.2}; mean {mean:.2}");
        assert!(mean.length() < 0.15, "{mean}");
        assert!(now > 0.75 * before && now < 1.1 * before && apart > 0.7 * apart_before);
    }

    /// The roller wave is heat-treated glass's, and never turns the picture back on itself.
    #[test]
    fn the_wave_never_folds_the_picture() {
        let s = pane(true);
        let share = |far: f32, hot: bool| s.call("wp_wave", vec![V::F(far), V::B(hot)]).unwrap().f();
        let steepest = 0.0011 * std::f32::consts::TAU / 0.30;
        for far in [2.0f32, 10.0, 21.0, 25.0, 60.0, 200.0] {
            assert_eq!(share(far, false), 0.0);
            assert!(2.0 * steepest * share(far, true) * far < 1.001, "{far} m");
        }
        assert_eq!(share(20.0, true), 1.0);
        assert!(2.0 * steepest * 60.0 > 2.0, "the fault: at 60 m the wave moved the ray back twice as far as a row moves it on");
    }

    /// Whatever the frame, a pixel has one block, and over four frames it shares with every neighbour.
    #[test]
    fn the_shared_rays_move_with_the_frame() {
        let text = |on| with(on, || {
            let s = with_shader_features(ShaderFeatures { pane_grid: true, ..ShaderFeatures::ALL }, || sf_select(crate::wgsl!("rt_reflect.wgsl")));
            let a = s.find("fn rr_share_base(").unwrap();
            s[a..a + s[a..].find("\n}\n").unwrap() + 3].to_string()
        });
        assert!(text(false).contains("return vec2i(g * 2u);") && !text(false).contains("rr.cam"));
        let src = format!("struct Rr {{ cam: vec4<f32> }};\n@group(0) @binding(0) var<uniform> rr: Rr;\n{}", text(true));
        let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        let mut with_me = std::collections::BTreeSet::new();
        for frame in 7..11 {
            s.store(&s.global("rr"), V::L(vec![V::vec(&[0.0, 0.0, 0.0, frame as f32])]));
            let mut owners = [[0; 8]; 8];
            for g in 0..25u32 {
                let V::L(b) = s.call("rr_share_base", vec![V::L(vec![V::U(g % 5), V::U(g / 5)])]).unwrap() else { panic!() };
                let [V::I(x), V::I(y)] = b[..] else { panic!("{b:?}") };
                let block: Vec<(i32, i32)> = (0..4).map(|i| (x + (i & 1), y + (i >> 1))).collect();
                for (x, y) in &block {
                    if (0..8).contains(x) && (0..8).contains(y) {
                        owners[*y as usize][*x as usize] += 1;
                    }
                }
                if block.contains(&(4, 4)) {
                    with_me.extend(block);
                }
            }
            assert_eq!(owners, [[1; 8]; 8], "frame {frame}");
        }
        assert_eq!(with_me.len(), 9, "a pixel and its eight neighbours");
    }
}
