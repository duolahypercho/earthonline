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

/// The switch on this thread: a [`with_car_lamp_master`] scope's, else the process's, or
/// the resident lab's toggle `car_lamp_master` (an A/B's side; outside the lab, unset).
pub fn car_lamp_master() -> bool {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| ON.load(Ordering::Relaxed) || crate::lab::toggle_bool("car_lamp_master", false))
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

/// `kind`'s colour as the light list carries it: on Rec. 709's edge toward D65, unit luminance.
pub fn thrown(kind: Kind) -> [f64; 3] {
    let xy = REC709.toward_d65(lamps().get(kind).xy);
    let c = REC709.rgb(xy, 1.0).map(|v| v.max(0.0));
    let y = luminance(c).max(1e-6);
    c.map(|v| v / y)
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
    /// the thrown ones are inside Rec. 709 (no negative part) on the same hue line.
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
            let (tx, cx) = (REC709.xy(t), REC709.xy(c));
            let d65 = [0.3127, 0.3290];
            let cross = (tx[0] - d65[0]) * (cx[1] - d65[1]) - (tx[1] - d65[1]) * (cx[0] - d65[0]);
            assert!(cross.abs() < 1e-6, "{kind:?}: the thrown colour on the emitted one's hue line through D65");
        }
        // plan 6.2's figures: red (1, -0.034, -0.016), amber (1, 0.206, -0.045) at R = 1
        let r = l.get(Kind::Stop).rec709();
        let a = l.get(Kind::TurnRear).rec709();
        assert!((r[1] + 0.034).abs() < 2e-3 && (r[2] + 0.016).abs() < 2e-3, "{r:?}");
        assert!((a[1] - 0.206).abs() < 2e-3 && (a[2] + 0.045).abs() < 2e-3, "{a:?}");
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
