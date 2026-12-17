//! (`--car-lamp-master`; CM6 of Docs/CAR-MATERIALS-PLAN.md, section 7.1) The cars' lamps
//! from their records (eo-agents `car_lamps`, `data/car-lamps.json`): FMVSS 108 design
//! intensities, one set of rear-lamp numbers, lamp colours from their chromaticity.
//!
//! Off by default; off, every shader text and every light this module touches is as
//! before, byte for byte: the shader's additions sit in `// sf:CAR_LAMP_MASTER+` blocks
//! (look.rs `sf_select` strips them), the record-set constants they declare are left
//! undeclared (car_records skips them), and every Rust reader below hands back its
//! caller's own value.
//!
//! Item 2, one set of rear-lamp numbers. Three sets drew the rear lamps:
//! - eo-render agents.rs (`--car-lamps`' light list and lamp model): tail 8 cd, stop
//!   100 cd, lit lens 0.0125 m^2;
//! - eo-sky lights.rs (`--rear-lamps`, on in the play look with the night photometry, and
//!   the traced dynamic lights): tail 10 cd, stop 120 cd, lens 0.03 m^2, SAE red
//!   (0.69, 0.30);
//! - eo-render sky_reflect.rs (`--lamp-streaks`): tail 8.2 cd, stop 105 cd.
//!
//! The records' set survives (car/lamp/tail and car/lamp/stop `design_cd`,
//! `lens_area_m2`; colour `chromaticity_xy`): they are the only ones checked against
//! FMVSS 108's own tables (Tables VIII and IX, today's regulation; eo-sky cites the SAE
//! J585/J586 practices it replaced, sky_reflect the European R7 range), each design
//! intensity is tested inside its table, and the lens area is the figure item 6 replaces
//! with each body's lit area measured from its mesh. With the switch the other two read
//! it; without it each keeps its own (removing them waits for the switch's default).
//!
//! Item 3, lamp colours. `AG_CAR_LED_RED` and `AG_CAR_LED_AMBER` (CM2's
//! car/master/emissive) are worked out from the stop and rear-turn records'
//! `chromaticity_xy` as linear Rec. 709 with the negative parts kept, at the luminance
//! today's constants carry (so the step changes the hue; item 6 sets the brightness
//! photometrically). The light list's lamp colours (what lamps throw on the street) are
//! the same chromaticities moved toward D65 onto Rec. 709's edge (`Gamut::toward_d65`):
//! a surface multiplies light per channel, and a negative channel there would make a
//! lit surface negative, not more saturated.

use eo_agents::car_lamps::{self, Kind, REC709};
use eo_assets::material_record::{RecordSet, Value};
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// (`--car-lamp-master` / `--no-car-lamp-master`; off by default) The cars' lamps from
/// their records. Read when the shaders are put together and each frame.
pub fn set_car_lamp_master(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The switch on this thread: a [`with_car_lamp_master`] scope's, else the process's.
pub fn car_lamp_master() -> bool {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| ON.load(Ordering::Relaxed))
}

/// `f` with the switch set on this thread only (tests build one side's pipelines while
/// other tests run).
pub fn with_car_lamp_master<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED.with(|s| s.replace(Some(on)));
    let out = f();
    SCOPED.with(|s| s.set(was));
    out
}

fn lamps() -> &'static car_lamps::Lamps {
    car_lamps::current()
}

fn luminance(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// `kind`'s colour in linear Rec. 709, negatives kept, at luminance `y`.
pub fn emitted(kind: Kind, y: f64) -> [f64; 3] {
    lamps().get(kind).rec709_unit().map(|c| c * y)
}

/// `kind`'s colour as the light list carries it: on Rec. 709's edge at the emitted colour's
/// Oklab hue (`into_709`, as the resolve shows the lamp itself), unit luminance.
pub fn thrown(kind: Kind) -> [f64; 3] {
    let c = into_709(lamps().get(kind).rec709_unit());
    let y = luminance(c).max(1e-6);
    c.map(|v| v / y)
}

fn oklab(c: [f64; 3]) -> [f64; 3] {
    let lms = [
        0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2],
        0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2],
        0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2],
    ];
    let [l, m, s] = lms.map(f64::cbrt);
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn oklab_inv(lab: [f64; 3]) -> [f64; 3] {
    let [ll, a, b] = lab;
    let l = (ll + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let m = (ll - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let s = (ll - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// (item 4) A colour out of Rec. 709 onto its edge at the colour's own Oklab lightness and
/// hue, the chroma cut to the most the edge holds: the CPU mirror of sky_resolve.wgsl
/// `rs_lamp_into_709` (the scene's first per-channel clamp, with the switch). A colour in
/// Rec. 709 comes back as it is.
pub fn into_709(c: [f64; 3]) -> [f64; 3] {
    if c.iter().all(|&v| v >= 0.0) {
        return c;
    }
    let lab = oklab(c);
    if lab[0] <= 0.0 {
        return [0.0; 3];
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let s = 0.5 * (lo + hi);
        if oklab_inv([lab[0], lab[1] * s, lab[2] * s]).iter().all(|&v| v >= 0.0) {
            lo = s;
        } else {
            hi = s;
        }
    }
    oklab_inv([lab[0], lab[1] * lo, lab[2] * lo]).map(|v| v.max(0.0))
}

/// Oklab hue (degrees) and chroma.
fn hue(c: [f64; 3]) -> (f64, f64) {
    let [_, a, b] = oklab(c);
    (b.atan2(a).to_degrees(), a.hypot(b))
}

/// The finishes' constants this compile writes: with the switch, `AG_CAR_LED_RED` and
/// `AG_CAR_LED_AMBER` from the stop and rear-turn records' chromaticity (item 3), at the
/// luminance the finishes give them; without it the finishes as they are.
pub fn finishes(set: &RecordSet) -> Option<RecordSet> {
    if !car_lamp_master() {
        return None;
    }
    let mut out = set.clone();
    for r in &mut out.records {
        for p in r.params.values_mut() {
            let kind = match p.wgsl.as_deref() {
                Some("AG_CAR_LED_RED") => Kind::Stop,
                Some("AG_CAR_LED_AMBER") => Kind::TurnRear,
                _ => continue,
            };
            let now = p.value.components().unwrap_or_else(|e| panic!("car records: {e:#}"));
            let y = luminance([now[0], now[1], now[2]]);
            p.value = Value::Vector(emitted(kind, y).to_vec());
        }
    }
    Some(out)
}

/// The rear lamps' one set of numbers (item 2): tail and stop intensity on the axis (cd),
/// the lit lens (m^2), the colour the light list throws (unit luminance). `legacy` is the
/// caller's own set, handed back without the switch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rear {
    pub tail_cd: f64,
    pub stop_cd: f64,
    pub lens_m2: f64,
    pub red: [f64; 3],
}

impl Rear {
    /// The records' set.
    pub fn records() -> Rear {
        let l = lamps();
        Rear {
            tail_cd: l.number(Kind::Tail, "design_cd"),
            stop_cd: l.number(Kind::Stop, "design_cd"),
            lens_m2: l.number(Kind::Tail, "lens_area_m2"),
            red: thrown(Kind::Tail),
        }
    }
}

/// The records' rear set with the switch, else `legacy`.
pub fn rear(legacy: Rear) -> Rear {
    if car_lamp_master() { Rear::records() } else { legacy }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The derived colours sit inside their J578 boxes and keep today's luminance;
    /// the thrown ones are inside Rec. 709 (no negative part) at the same Oklab hue.
    #[test]
    fn car_lamp_master_colours_come_from_the_records() {
        let l = lamps();
        for (kind, today) in [(Kind::Stop, [1.0, 0.012, 0.004]), (Kind::TurnRear, [1.0, 0.32, 0.0])] {
            let c = emitted(kind, luminance(today));
            // (the primaries' own Y row against BT.709's rounded weights: within 1e-4)
            assert!((luminance(c) / luminance(today) - 1.0).abs() < 1e-3, "{kind:?} {c:?}");
            assert!(c[1].min(c[2]) < 0.0 || kind == Kind::TurnRear, "{kind:?} {c:?}: J578 red lies outside Rec. 709");
            assert!(c[2] < 0.0, "{kind:?} {c:?}: blue negative");
            assert!(l.inside(l.get(kind).colour, REC709.xy(c)), "{kind:?} {:?}", REC709.xy(c));
            let t = thrown(kind);
            assert!(t.iter().all(|&v| v >= 0.0) && (luminance(t) - 1.0).abs() < 1e-9, "{kind:?} {t:?}");
            // (chroma against lightness: the two sit at different luminance)
            let ((ht, ct), (hc, cc)) = (hue(t), hue(c));
            let (lt, lc) = (oklab(t)[0], oklab(c)[0]);
            assert!((ht - hc).abs() < 1e-3 && ct / lt < cc / lc, "{kind:?}: the thrown colour at the emitted one's Oklab hue {hc}, less chroma ({ht} {ct} {cc})");
            assert!(t.iter().cloned().fold(f64::MAX, f64::min) < 1e-9, "{kind:?} {t:?}: on Rec. 709's edge");
        }
        // plan 6.2's figures: red (1, -0.034, -0.016), amber (1, 0.206, -0.045) at R = 1
        let r = l.get(Kind::Stop).rec709();
        let a = l.get(Kind::TurnRear).rec709();
        assert!((r[1] + 0.034).abs() < 2e-3 && (r[2] + 0.016).abs() < 2e-3, "{r:?}");
        assert!((a[1] - 0.206).abs() < 2e-3 && (a[2] + 0.045).abs() < 2e-3, "{a:?}");
    }

    /// (item 4) The scene's first per-channel clamp on the way out (sky_resolve.wgsl
    /// `rs_scene`), on the GPU: a lamp's J578 colour lands on Rec. 709's edge at its own Oklab
    /// hue, as the CPU mirror (`into_709`) and the light list (`thrown`) put it, its luminance
    /// within 3%, where the clamp lifted red's 14% and turned amber's hue 7 degrees; a colour
    /// in Rec. 709 comes back as it came, one with no light goes to black. Without the switch
    /// the resolve's text has none of it.
    #[test]
    fn car_lamp_master_resolve_keeps_a_lamps_hue_and_luminance() {
        let pick = |on| with_car_lamp_master(on, || crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl")));
        let (off, on) = (pick(false), pick(true));
        assert!(!off.contains("rs_lamp_into_709") && !off.contains("CAR_LAMP_MASTER"), "off: the resolve as it was");
        let start = on.find("fn rs_lamp_oklab(").expect("the switch keeps rs_lamp_oklab");
        let last = on.find("fn rs_lamp_into_709(").expect("the switch keeps rs_lamp_into_709");
        let end = last + on[last..].find("\n}").expect("unterminated function") + 2;
        let map = &on[start..end];
        const YS: [f64; 5] = [0.01, 0.2, 1.0, 10.0, 1000.0];
        const KINDS: [Kind; 3] = [Kind::Stop, Kind::Tail, Kind::TurnRear];
        let mut inputs: Vec<[f64; 3]> = KINDS.iter().flat_map(|&k| YS.iter().map(move |&y| emitted(k, y))).collect();
        // in Rec. 709 (back as it came), no light, a negative luminance
        let edge = [[0.4, 0.3, 0.2], [-1.0, -1.0, -1.0], [0.1, -1.0, 0.0]];
        inputs.extend(edge);
        let v3 = |c: [f64; 3]| format!("vec3f({:?}, {:?}, {:?})", c[0] as f32, c[1] as f32, c[2] as f32);
        let n = inputs.len();
        let list = inputs.iter().map(|&c| v3(c)).collect::<Vec<_>>().join(", ");
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;\n{map}\n@compute @workgroup_size(1)\nfn furnace(@builtin(global_invocation_id) id: vec3u) {{\n    let c = array<vec3f, {n}>({list})[id.x];\n    results[2u * id.x] = vec4f(rs_lamp_into_709(c), 0.);\n    results[2u * id.x + 1u] = vec4f(c, 0.);\n}}\n"
        );
        let Some(cells) = crate::metal_energy_tests::read_grid(src, n as u32, 1) else { return };
        let got = |i: usize| [cells[i][0], cells[i][1], cells[i][2]].map(f64::from);
        for (ki, &kind) in KINDS.iter().enumerate() {
            for (yi, &y) in YS.iter().enumerate() {
                let i = ki * YS.len() + yi;
                let (c, out) = (inputs[i], got(i));
                let l = luminance(c);
                let (mirror, list) = (into_709(c), thrown(kind).map(|v| v * luminance(out)));
                assert!(out.iter().all(|&v| v >= 0.0), "{kind:?} Y {y}: {out:?}");
                assert!((luminance(out) / l - 1.0).abs() < 0.03, "{kind:?} Y {y}: luminance {} of {l}", luminance(out));
                assert!((hue(out).0 - hue(c).0).abs() < 0.05, "{kind:?} Y {y}: Oklab hue {:?} of {:?}", hue(out), hue(c));
                let top = out.iter().cloned().fold(0.0, f64::max);
                assert!(out.iter().cloned().fold(f64::MAX, f64::min) <= 1e-4 * top, "{kind:?} Y {y}: {out:?} on the edge");
                for ch in 0..3 {
                    assert!((out[ch] - mirror[ch]).abs() <= 1e-4 * top, "{kind:?} Y {y}: {out:?} where the mirror's is {mirror:?}");
                    assert!((out[ch] - list[ch]).abs() <= 1e-4 * top, "{kind:?} Y {y}: {out:?} where the light list's is {list:?}");
                }
                let clipped = c.map(|v| v.max(0.0));
                if yi == 2 {
                    eprintln!(
                        "{kind:?}: emitted {c:.4?} (Oklab hue {:.1}), mapped {out:.4?} (hue {:.1}, luminance x{:.3}, xy {:.4?}), clipped {clipped:.4?} (hue {:.1}, luminance x{:.3})",
                        hue(c).0,
                        hue(out).0,
                        luminance(out) / l,
                        REC709.xy(out),
                        hue(clipped).0,
                        luminance(clipped) / l
                    );
                }
            }
        }
        let k = KINDS.len() * YS.len();
        let back = got(k);
        assert_eq!(back.map(|v| v as f32), edge[0].map(|v| v as f32), "in Rec. 709: as it came");
        assert_eq!(got(k + 1), [0.0; 3]);
        assert_eq!(got(k + 2), [0.0; 3]);
    }

    #[test]
    fn car_lamp_master_rear_set_is_the_records() {
        let r = Rear::records();
        assert_eq!((r.tail_cd, r.stop_cd, r.lens_m2), (8.0, 100.0, 0.0125));
        assert_eq!((r.tail_cd, r.stop_cd, r.lens_m2), (crate::agents::TAIL_LAMP_CD, crate::agents::STOP_LAMP_CD, crate::agents::REAR_LAMP_LENS_M2), "agents.rs's set is the records'");
        let legacy = Rear { tail_cd: 10.0, stop_cd: 120.0, lens_m2: 0.03, red: [1.0; 3] };
        assert_eq!(rear(legacy), legacy, "off: the caller's own set");
    }
}
