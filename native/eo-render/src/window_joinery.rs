//! (`--window-joinery`, off by default; `--no-window-joinery`) The frame round a pane: the sash or
//! mullion, its putty or gasket line, its depth over the glass and its paint, for every kit, region
//! and authored window.
//!
//! What a pixel sees of it is worked out from the pixel's own footprint on the glass, along the wall
//! and up it apart: the exact share of that box the frame covers (`open`). So a bar thinner than a
//! pixel keeps its weight and never breaks into dots, near, at a slant or far away. Where the kit
//! draws the real bars (its near rung) only the line beside them is added here; where it leaves them
//! out (its middle rung) the same frame is drawn here; and the far city gives its window share the
//! same frame's mean (`far_share`).
//!
//! The code is window_joinery.wgsl; this file holds its numbers and mirrors its sums for the tests.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--window-joinery", "--no-window-joinery"];

// Wood sashes. US Commercial Standard CS163-49, "Ponderosa pine windows, sash and screens"
// (National Bureau of Standards), figure 1 and the table of check-rail windows 1 3/8 in thick.
/// The face of a sash's stile and top rail: 1 29/32 in.
pub const STILE_M: f32 = 0.0484;
/// How much taller the bottom rail is: 3 in against 1 29/32 in.
pub const BOTTOM_RAIL_MORE_M: f32 = 0.0762 - 0.0484;
/// The putty beside each member: the glass rabbet, 3/16 in.
pub const PUTTY_M: f32 = 0.0048;
/// How far the sash's face stands in front of its glass: 1/2 in, read off figure 1.
pub const SASH_LIP_M: f32 = 0.0127;

// The kit's own frames (eo-kit elevation.rs), which these must meet without a step.
/// A window's frame, and the bars in it (0.7 of that).
pub const KIT_FRAME_M: f32 = 0.07;
pub const KIT_BAR_M: f32 = 0.049;
/// How far that frame laps over the edge of the pane behind it (half its width).
pub const KIT_LAP_M: f32 = 0.035;
/// A double-hung window's meeting rail: this share of the opening's height up (as a share of the
/// pane and an offset, the pane being `KIT_LAP_M` shorter at each end), in openings this large.
pub const MEETING_RAIL: [f32; 2] = [0.54, 0.0028];
pub const MEETING_RAIL_FROM_M: [f32; 2] = [0.58, 1.18];
/// Panes wider than these have one bar and two.
pub const HOME_BARS_FROM_M: [f32; 2] = [1.35, 2.25];

// Aluminium. Kawneer 1600 Wall System1/2: a 2 1/2 in sight line; Trifab VersaGlaze 451: 2 in.
pub const MULLION_M: f32 = 0.0635;
pub const STOREFRONT_M: f32 = 0.0508;
/// A glazing module, the width offices and shop fronts are divided to (rooms.wgsl `OF_MODULE`).
pub const MODULE_M: f32 = 1.5;
/// How far a mullion's cap stands in front of its glass.
/// estimate: 3/4 in, a common snap-on cap; no published figure was found.
pub const CAP_LIP_M: f32 = 0.019;
/// The black gasket beside it. estimate: 1/4 in, as wide as the cap's own bite looks in photographs.
pub const GASKET_M: f32 = 0.0064;

/// Panes smaller than this are lanterns, vents and door lights: no sash of their own.
pub const LEAST_M: [f32; 2] = [0.45, 0.55];
/// A frame's side seen at a slant reaches at most this far over the glass.
pub const REACH_M: f32 = 0.06;

/// The kit's `painted-white` (#e6e3dc) and its roughness (eo-assets kit-material-specs.json).
pub const PAINT: [f32; 3] = [0.791, 0.767, 0.716];
pub const PAINT_ROUGH: f32 = 0.8;
/// The kit's dark `anodized-aluminium` (#3a3d40) as a wall far off, its roughness, and near: half of
/// that scattered, the rest a sheen. estimate: the split; the metal has no diffuse colour of its own.
pub const ALUMINIUM: [f32; 3] = [0.0423, 0.0467, 0.0513];
pub const ALUMINIUM_ROUGH: f32 = 0.36;
/// estimate: black EPDM rubber.
pub const GASKET: [f32; 3] = [0.02, 0.02, 0.02];
/// estimate: the light a rabbet a few millimetres wide keeps between its face and the glass.
pub const RABBET_LIGHT: f32 = 0.7;
/// estimate: what a reflection loses where it shows the frame's own shaded side, not the sky.
pub const LIP_LOSS: f32 = 0.6;
/// estimate: how much sooner a bottom rail's paint fails, as a share of a repaint's 30 years: water
/// stands on it (weathering.rs `PEEL_*` holds the paint's own ageing).
pub const RAIL_AGE: f32 = 0.25;

/// The pane a far wall's window share is made of. estimate: the kit's usual home window, 1.1 x 1.6 m.
pub const FAR_HOME_M: [f32; 2] = [1.1, 1.6];

fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// The command line alone.
fn at_start() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()))
}

/// `--window-joinery`, or a live A/B job's `window_joinery` (lab.rs).
pub fn on() -> bool {
    crate::lab::toggle_bool("window_joinery", at_start())
}

/// Whether the city's vertex shader may read the materials (lib.rs lays that out once, at start).
/// Always, in a game started with the switch.
pub static VERTEX_READS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The vertex shader's own part (draw.wgsl `vs`): which corner of its pane a glass vertex is. A shader
/// that so much as names the materials there needs the layout to allow it, so they are named only
/// where it does; without them a pane's size stays the one its bytes round to.
pub(crate) fn corner_wgsl(reads: bool) -> String {
    let body = if reads { "select(ft, step(vec2<f32>(0.5), at), (materials[material].flags & F_GLASS) != 0u)" } else { "ft" };
    format!("fn jn_corner(material: u32, ft: vec2<f32>, at: vec2<f32>) -> vec2<f32> {{\n    return {body};\n}}\n")
}

/// Bars across one axis of a pane: how many, the first's centre, their pitch and their face (m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bars {
    pub count: f32,
    pub first: f32,
    pub pitch: f32,
    pub width: f32,
}

/// Metres of the bars below `x`.
fn bars_below(x: f32, b: Bars) -> f32 {
    let k = ((x - b.first) / b.pitch + 0.5).floor().clamp(0.0, b.count - 1.0);
    k * b.width + (x - (b.first + k * b.pitch - 0.5 * b.width)).clamp(0.0, b.width)
}

/// The share of a pixel `f` metres wide at `x` on a pane `size` long that no member covers: frame
/// members `lo` and `hi` wide at the pane's ends and the bars between, each reaching `up` further on
/// its upper side and `dn` on its lower. The pixel counts only where the pane is.
pub fn open(x: f32, f: f32, size: f32, lo: f32, hi: f32, bars: Bars, up: f32, dn: f32) -> f32 {
    let (a, b) = ((x - 0.5 * f).max(0.0), (x + 0.5 * f).min(size));
    let span = (b - a).max(1e-4);
    let mut clear = (b.min(size - hi - dn) - a.max(lo + up)).max(0.0);
    if bars.count > 0.5 {
        let wide = Bars { first: bars.first + 0.5 * (up - dn), width: bars.width + up + dn, ..bars };
        clear -= bars_below(b, wide) - bars_below(a, wide);
    }
    (clear / span).clamp(0.0, 1.0)
}

/// The mean share of a home's window its frame and meeting rail cover.
pub fn far_home() -> f32 {
    let [w, h] = FAR_HOME_M;
    let p = 2.0 * PUTTY_M;
    let x = (w - 2.0 * KIT_FRAME_M - p) / w;
    let y = (h - 2.0 * KIT_FRAME_M - BOTTOM_RAIL_MORE_M - p - (KIT_BAR_M + p)) / h;
    1.0 - x * y
}

/// The mean share of a curtain wall's glass its mullions cover (its floors are the wall's own).
pub fn far_office() -> f32 {
    (MULLION_M + 2.0 * GASKET_M) / MODULE_M
}

/// The switch's constants and its code (rooms.rs `wgsl_constants` puts them in every city shader).
pub fn wgsl() -> String {
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let mut s = format!("\n// generated by window_joinery.rs\nconst JN_ON: bool = {};\n", on());
    for (k, v) in [
        ("JN_STILE", STILE_M),
        ("JN_BOTTOM_MORE", BOTTOM_RAIL_MORE_M),
        ("JN_PUTTY", PUTTY_M),
        ("JN_SASH_LIP", SASH_LIP_M),
        ("JN_KIT_FRAME", KIT_FRAME_M),
        ("JN_KIT_BAR", KIT_BAR_M),
        ("JN_KIT_LAP", KIT_LAP_M),
        ("JN_MULLION", MULLION_M),
        ("JN_STOREFRONT", STOREFRONT_M),
        ("JN_MODULE", MODULE_M),
        ("JN_CAP_LIP", CAP_LIP_M),
        ("JN_GASKET_M", GASKET_M),
        ("JN_REACH", REACH_M),
        ("JN_PAINT_ROUGH", PAINT_ROUGH),
        ("JN_ALUMINIUM_ROUGH", ALUMINIUM_ROUGH),
        ("JN_RABBET_LIGHT", RABBET_LIGHT),
        ("JN_LIP_LOSS", LIP_LOSS),
        ("JN_RAIL_AGE", RAIL_AGE),
        ("JN_FAR_HOME", far_home()),
        ("JN_FAR_OFFICE", far_office()),
        ("JN_ALUMINIUM_LANE", -128.0 - crate::finish::Finish::Aluminium as u8 as f32),
        ("JN_BRUSHED_LANE", eo_assets::glb::BRUSHED_FINISH - crate::finish::Finish::Aluminium as u8 as f32),
    ] {
        s.push_str(&format!("const {k}: f32 = {v:?};\n"));
    }
    for (k, v) in [("JN_LEAST", LEAST_M), ("JN_RAIL_AT", MEETING_RAIL), ("JN_RAIL_FROM", MEETING_RAIL_FROM_M), ("JN_HOME_BARS", HOME_BARS_FROM_M)] {
        s.push_str(&format!("const {k}: vec2<f32> = vec2<f32>({:?}, {:?});\n", v[0], v[1]));
    }
    for (k, v) in [("JN_PAINT", PAINT), ("JN_ALUMINIUM", ALUMINIUM), ("JN_GASKET", GASKET)] {
        s.push_str(&format!("const {k}: vec3<f32> = {};\n", v3(v)));
    }
    s.push_str(&corner_wgsl(on() && (at_start() || VERTEX_READS.load(std::sync::atomic::Ordering::Relaxed))));
    s.push_str(crate::shader_src::live_wgsl!("window_joinery.wgsl"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home_rail(h: f32) -> Bars {
        Bars { count: 1.0, first: MEETING_RAIL[0] * h + MEETING_RAIL[1], pitch: 1.0, width: KIT_BAR_M }
    }

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&["--play", "--play-look"]) && a(&["--window-joinery"]));
        assert!(!a(&["--window-joinery", "--no-window-joinery"]) && a(&["--no-window-joinery", "--window-joinery"]));
        let s = wgsl();
        assert!(s.contains(&format!("const JN_ON: bool = {};", on())), "the shader follows the switch");
        assert!(crate::rooms::wgsl_constants().contains("fn jn_open("), "every city shader holds it");
        assert!(!corner_wgsl(false).contains("materials["), "off, the vertex shader asks nothing new of its layout");
        assert!(corner_wgsl(true).contains("materials[material].flags & F_GLASS"));
    }

    /// The share is the exact one: against 4,000 points across the pixel's part of the pane, for any
    /// place, footprint, bar count and slant.
    #[test]
    fn a_pixels_share_of_a_frame_is_exact() {
        let bars = [Bars::default(), home_rail(1.6), Bars { count: 3.0, first: 0.4, pitch: 0.4, width: 0.049 }];
        for bars in bars {
            for (up, dn) in [(0.0048, 0.0048), (0.03, 0.0048), (0.012, -0.012)] {
                for f in [0.001f32, 0.01, 0.05, 0.12, 0.6, 3.0] {
                    for i in 0..40 {
                        let x = 1.6 * (i as f32 + 0.5) / 40.0;
                        let (a, b) = ((x - 0.5 * f).max(0.0), (x + 0.5 * f).min(1.6));
                        let clear = |p: f32| {
                            p >= 0.07 + up
                                && p <= 1.6 - 0.07 - dn
                                && (0..bars.count as i32).all(|k| {
                                    let c = bars.first + k as f32 * bars.pitch;
                                    p < c - 0.5 * bars.width - dn || p > c + 0.5 * bars.width + up
                                })
                        };
                        let n = 4000;
                        let want = (0..n).filter(|&j| clear(a + (b - a) * (j as f32 + 0.5) / n as f32)).count() as f32 / n as f32;
                        let got = open(x, f, 1.6, 0.07, 0.07, bars, up, dn);
                        assert!((got - want).abs() < 4e-3, "{bars:?} up {up} dn {dn} f {f} x {x}: {got} against {want}");
                    }
                }
            }
        }
    }

    /// A row of pixels across a window adds up to the frame it covers, whatever their size and
    /// wherever they fall: nothing drops out between two pixels and nothing is counted twice.
    #[test]
    fn a_thin_bar_keeps_its_weight_at_every_distance() {
        let (h, rail) = (1.6, home_rail(1.6));
        let covered = 2.0 * KIT_FRAME_M + BOTTOM_RAIL_MORE_M + KIT_BAR_M + 4.0 * PUTTY_M;
        for f in [0.004f32, 0.03, 0.11, 0.37, 0.8] {
            for shift in 0..8 {
                let start = -f * shift as f32 / 8.0;
                let mut sum = 0.0;
                let mut lo = start;
                while lo < h {
                    let part = (lo + f).min(h) - lo.max(0.0);
                    if part > 1e-5 {
                        sum += part * (1.0 - open(lo + 0.5 * f, f, h, KIT_FRAME_M + BOTTOM_RAIL_MORE_M, KIT_FRAME_M, rail, PUTTY_M, PUTTY_M));
                    }
                    lo += f;
                }
                assert!((sum - covered).abs() < 2e-3, "pixels of {f} m from {start}: {sum} m of frame, {covered} m drawn");
            }
        }
    }

    /// Far off the window's share is the near frame's own mean.
    #[test]
    fn the_far_share_is_the_near_frames_mean() {
        let [w, h] = FAR_HOME_M;
        let whole = |size: f32, lo: f32, hi: f32, bars: Bars, p: f32| open(0.5 * size, size, size, lo, hi, bars, p, p);
        let home = 1.0
            - whole(w, KIT_FRAME_M, KIT_FRAME_M, Bars::default(), PUTTY_M)
                * whole(h, KIT_FRAME_M + BOTTOM_RAIL_MORE_M, KIT_FRAME_M, home_rail(h), PUTTY_M);
        assert!((home - far_home()).abs() < 1e-4, "{home} against {}", far_home());
        assert!(w < HOME_BARS_FROM_M[0] && h > MEETING_RAIL_FROM_M[1], "a window of one light with a meeting rail");
        let module = Bars { count: 9.0, first: MODULE_M, pitch: MODULE_M, width: MULLION_M };
        let office = 1.0 - open(4.0 * MODULE_M + 0.4, MODULE_M, 10.0 * MODULE_M, -1e3, -1e3, module, GASKET_M, GASKET_M);
        assert!((office - far_office()).abs() < 1e-4, "{office} against {}", far_office());
        println!("a far home window's frame covers {:.1} %, a curtain wall's mullions {:.1} %", far_home() * 100.0, far_office() * 100.0);
    }

    /// The shader's sums are the ones above, and it is called only behind the switch.
    #[test]
    fn the_shader_holds_these_sums() {
        let s = crate::wgsl!("window_joinery.wgsl");
        for line in [
            "    let k = clamp(floor((x - b.y) / b.z + 0.5), 0.0, b.x - 1.0);\n",
            "    return k * b.w + clamp(x - (b.y + k * b.z - 0.5 * b.w), 0.0, b.w);\n",
            "    let a = max(x - 0.5 * f, 0.0);\n",
            "    let b = min(x + 0.5 * f, size);\n",
            "    var clear = max(min(b, size - hi - dn) - max(a, lo + up), 0.0);\n",
        ] {
            assert!(s.contains(line), "window_joinery.wgsl: {line}");
        }
        let calls = |text: &str, f: &str| text.matches(f).count();
        let draw = crate::wgsl!("draw.wgsl");
        assert_eq!((calls(draw, "jn_kit("), calls(draw, "jn_authored(")), (2, 1), "the blended panes, the opaque ones and the authored ones");
        assert_eq!(calls(draw, "if (JN_ON"), 4, "each behind the switch, and the vertex's");
        assert_eq!(calls(crate::wgsl!("rooms.wgsl"), "&& !JN_ON"), 2, "both painted sashes step back");
    }
}
