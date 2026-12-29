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
//! Items 3 and 4, lamp colours. Every lamp colour the switch puts into the shaders
//! (`AG_CAR_LED_RED` and `AG_CAR_LED_AMBER`, CM2's car/master/emissive, at the luminance
//! today's constants carry; the light list's colours, what lamps throw on the street) is
//! its record's colour as drawn (eo-agents `Lamp::rec709_drawn`, the records'
//! `chromaticity_xy_rec709`): the measured `chromaticity_xy` brought onto Rec. 709's edge
//! once, when the records are read, at its own Oklab lightness and hue. A J578 red or amber
//! lies outside Rec. 709 (plan 6.2), and a negative channel in an input is the only way a
//! pixel goes negative: lighting, blending and the probes are sums of non-negative terms
//! times their inputs. So no shader changes for it, and no pixel meets a per-channel clamp
//! with a lamp's colour; clamping one there lifted J578 red's luminance 14% and turned
//! J578 amber's hue 7 degrees to orange. Display P3 output (an owner decision) would draw
//! nearer the measured colours.
//!
//! Item 6, photometric intensity and shape, for the signal lamps (tail, stop, turn,
//! reverse): the luminance toward the eye is the table's intensity there over the lamp's
//! lit lens seen from there, `I(h, v) / (A cos)`, in the frame's radiance units
//! (agents_draw.wgsl `ag_lm_units`, the street signals' day-to-night scale). `I(h, v)` is
//! each table's minimums on a grid (`grid`), scaled so H-V is the design intensity, fading
//! past the table's last points onto the rear lamps' floor (agents.rs `REAR_LAMP_FLOOR`);
//! `A` is each body's lit lens per lamp, measured from its mesh at load (`lamp_areas`,
//! group 2 binding 17 with `--car-materials`; the record's `lens_area_m2` without). The
//! looks' night recolours and holds no longer apply to these lenses. Headlamps and running
//! lamps keep their emission: the low beam's record is a cut-off beam whose glare points
//! carry maxima only.

use eo_agents::automotive::high_stop::HighStop;
use eo_agents::car_lamps::{self, Kind};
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
    SCOPED.with(|s| s.get()).unwrap_or_else(|| crate::lab::toggle_bool("car_lamp_master", ON.load(Ordering::Relaxed)))
}

/// `f` with the switch set on this thread only (tests build one side's pipelines while
/// other tests run).
pub fn with_car_lamp_master<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED.with(|s| s.replace(Some(on)));
    let out = f();
    SCOPED.with(|s| s.set(was));
    out
}

/// (item 10) Whether CM3's car state (car_age.wgsl `ag_wear_state`, which car_wear.rs appends
/// to the cars' draw text with `--car-wear`) is in the cars' draw text; the covers then take
/// their build year and haze from it (`CAR_LAMP_AGE`): `car_wear::active()`, the guard car_wear.rs
/// appends car_age.wgsl under.
pub fn wear_state_compiled() -> bool {
    crate::car_wear::active()
}

fn lamps() -> &'static car_lamps::Lamps {
    car_lamps::current()
}

fn luminance(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// `kind`'s colour as the shaders draw it (`Lamp::rec709_drawn`: inside Rec. 709, at the
/// measured colour's Oklab hue), linear Rec. 709 at luminance `y`.
pub fn emitted(kind: Kind, y: f64) -> [f64; 3] {
    lamps().get(kind).rec709_drawn().map(|c| c * y)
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
            red: emitted(Kind::Tail, 1.0),
        }
    }
}

/// The records' rear set with the switch, else `legacy`.
pub fn rear(legacy: Rear) -> Rear {
    if car_lamp_master() { Rear::records() } else { legacy }
}

/// A rear lamp's cone in the light lists (full within, none past; deg), for the shaders that
/// take a cone and not `REAR_LOBE` (traced hits, the radiance cache, people and cars near it):
/// with the switch, the one that sends out as much light as the lobe.
pub fn rear_cone_deg() -> (f64, f64) {
    use eo_sky::lights::{REAR_INNER_DEG, REAR_OUTER_DEG, REAR_SAME_LIGHT_DEG};
    if car_lamp_master() { (0.0, REAR_SAME_LIGHT_DEG) } else { (REAR_INNER_DEG, REAR_OUTER_DEG) }
}

/// (item 9) The light list's turn, hazard and reversing lights from the records (agents_lamps.wgsl
/// `lt_signal_lights`: one light each at the rear, its intensity in cd): one rear turn lamp's
/// design intensity, both for the hazards, both reversing lamps', their colours as drawn at
/// unit luminance. The tail and stop lamps' lights are the records' already (`rear`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalLights {
    pub turn_cd: f64,
    pub hazard_cd: f64,
    pub reverse_cd: f64,
    pub amber: [f64; 3],
    pub white: [f64; 3],
}

impl SignalLights {
    pub fn records() -> Self {
        let l = lamps();
        let turn = l.number(Kind::TurnRear, "design_cd");
        SignalLights { turn_cd: turn, hazard_cd: 2.0 * turn, reverse_cd: 2.0 * l.number(Kind::Reverse, "design_cd"), amber: emitted(Kind::TurnRear, 1.0), white: emitted(Kind::Reverse, 1.0) }
    }
}

/// An emergency vehicle's roof warning lamps (car/lamp/warning, California's Class C): the
/// intensity on the axis by colour (cd), the flashes a second and the share of one each side is
/// lit, the source's size (m^2), the red and the blue at unit luminance (yellow is the turn
/// lamps' amber). The left side shows red (yellow on a tow truck), the right blue on a police
/// car, red on an ambulance, yellow on a tow truck or a fire engine; the two take turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Warning {
    pub red_cd: f64,
    pub yellow_cd: f64,
    pub blue_cd: f64,
    pub hz: f64,
    pub lit: f64,
    pub lens_m2: f64,
    pub red: [f64; 3],
    pub blue: [f64; 3],
}

impl Warning {
    pub fn records() -> Self {
        use eo_agents::car_lamps::REC709;
        let l = lamps();
        let n = |name: &str| l.number(Kind::Warning, name);
        let cd = n("design_cd");
        let xy = l.set.get(Kind::Warning.id()).and_then(|r| r.param("chromaticity_xy_blue").ok()).and_then(|p| p.value.components().ok()).expect("car/lamp/warning: chromaticity_xy_blue");
        // The record knows the blue by its dominant wavelength alone, which white mixed in keeps:
        // the least white that brings it inside Rec. 709. (`into_rec709`'s Oklab hue, made for
        // surface colours, bends a spectral blue this far out to a sky blue, green at 0.47 of blue.)
        let blue = REC709.rgb([xy[0], xy[1]], 1.0);
        let white = -blue.iter().copied().fold(0.0, f64::min);
        let blue = blue.map(|c| c + white);
        let y = luminance(blue);
        Warning {
            red_cd: cd,
            yellow_cd: cd * n("yellow_share"),
            blue_cd: cd * n("blue_share"),
            hz: n("flashes_per_min") / 60.0,
            lit: n("lit_share"),
            lens_m2: n("lens_area_m2"),
            red: emitted(Kind::Warning, 1.0),
            blue: blue.map(|c| c / y),
        }
    }

    /// Its constants and `<prefix lower>_lm_warning(kind, right)`, a side's colour (unit
    /// luminance) with its intensity over red's in w, and `.._warning_right(t, phase, still)`,
    /// which side is lit: for the cars' draw (`AG`) and the light list (`LT`).
    fn wgsl(&self, prefix: &str) -> String {
        let low = prefix.to_lowercase();
        let v3 = |c: [f64; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0] as f32, c[1] as f32, c[2] as f32);
        format!(
            "// the roof warning lamps (car/lamp/warning; car_lamp_master.rs `Warning`)\nconst {prefix}_LM_WARN_CD: f32 = {:?};\nconst {prefix}_LM_WARN_M2: f32 = {:?};\n\
             /// Strobe kind 0 police, 1 ambulance, 2 tow truck, 3 fire engine.\nfn {low}_lm_warning(kind: u32, right: bool) -> vec4<f32> {{\n    if (kind == 2u || (kind == 3u && right)) {{\n        return vec4<f32>({}, {:?});\n    }}\n    if (kind == 0u && right) {{\n        return vec4<f32>({}, {:?});\n    }}\n    return vec4<f32>({}, 1.0);\n}}\n\
             /// Whether the right side is the lit one at `t` s (`still`: a held frame, by the agent's phase flag).\nfn {low}_lm_warning_right(t: f32, stagger: f32, still: bool) -> bool {{\n    return select(fract(t * {:?} + stagger) >= {:?}, still, t <= 0.01);\n}}\n",
            self.red_cd as f32,
            self.lens_m2 as f32,
            v3(emitted(Kind::TurnRear, 1.0)),
            (self.yellow_cd / self.red_cd) as f32,
            v3(self.blue),
            (self.blue_cd / self.red_cd) as f32,
            v3(self.red),
            self.hz as f32,
            self.lit as f32,
        )
    }
}

/// The light list's warning lights (agents_lamps.wgsl `lt_signal_lights`' first part, with the
/// switch): the lit side's lamp ahead and its lamp behind, each lighting as the rear lamps' lobe
/// (eo-sky `REAR_LOBE`, close to Class C's own fall to the sides: a test), from the
/// top of the body.
const WARNING_LIGHTS: &str = "    // 1. (`--car-lamp-master`) The roof warning lamps (car/lamp/warning), lit even when parked.
    if ((a.flags & LT_FLAG_EMERGENCY_STROBE) != 0u) {
        let right = lt_lm_warning_right(t, stagger, (a.flags & LT_FLAG_STROBE_PHASE) != 0u);
        let lamp = lt_lm_warning((a.flags >> LT_FLAG_STROBE_KIND_SHIFT) & 3u, right);
        let cd = LT_LM_WARN_CD * lamp.w;
        for (var s = 0; s < 2; s = s + 1) {
            let ahead = select(-1.0, 1.0, s == 0);
            var l: SkyLight;
            l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(select(0.37, -0.37, right), 2.0 * m.center.y - 0.03, m.center.z + 0.12 * ahead) * a.scale);
            l.intensity = scale_cd * cd;
            l.color = lamp.rgb;
            l.range = sqrt(cd / LT_REAR_REACH_LUX);
            l.dir = normalize(lt_rotate(a.rot, vec3<f32>(0.0, 0.0, ahead)));
            l.cos_outer = LT_REAR_COS_OUTER;
            l.cos_inner = LT_REAR_COS_INNER;
            l.kind = select(NT_REAR_KIND, LT_REAR_KIND, LT_CAR_LAMPS);
            l.size = LT_LM_WARN_M2;
            l.pad = 0.0;
            if (lt_visible(l.pos, l.range)) {
                lt_push(l);
            }
        }
    }

";

/// sky_streaks.wgsl's pick (sky.rs): a warning lamp streaks on the wet street from the frame's
/// list (`Warning::lens_m2` tells it from a rear lamp, which streaks from the cars' own records).
pub fn streaks_wgsl(text: &str) -> String {
    if !car_lamp_master() {
        return text.to_string();
    }
    let from = "(RL_ON && l.kind == NT_REAR_KIND)))";
    assert_eq!(text.matches(from).count(), 1, "sky_streaks.wgsl: `{from}` once");
    text.replace(from, "(RL_ON && l.kind == NT_REAR_KIND)) && l.size != LT_LM_WARN_M2)")
}

/// The light list's text (agents.rs `car_lamps_wgsl`): with the switch, agents_lamps.wgsl's
/// turn, hazard and reversing lights at `SignalLights::records` and its warning lights at
/// `Warning::records`; off, the text as it is. (Its own figures stand until then: 160 and
/// 240 cd amber, 340 cd white, 1850 cd straight down for a warning light.)
pub fn signal_lights_wgsl(lamps_wgsl: &str) -> String {
    if !car_lamp_master() {
        return lamps_wgsl.to_string();
    }
    let s = SignalLights::records();
    let v3 = |c: [f64; 3]| format!("vec3<f32>({:.6}, {:.6}, {:.6})", c[0], c[1], c[2]);
    let mut text = format!(
        "// (`--car-lamp-master`, item 9) the turn and reversing lights' colours from the records (car_lamp_master.rs)\nconst LT_LM_AMBER = {};\nconst LT_LM_WHITE = {};\n",
        v3(s.amber),
        v3(s.white)
    ) + &Warning::records().wgsl("LT")
        + lamps_wgsl;
    let part = |n: u32| text.find(&format!("    // {n}. ")).unwrap_or_else(|| panic!("agents_lamps.wgsl: part {n}"));
    text.replace_range(part(1)..part(2), WARNING_LIGHTS);
    for (from, to) in [
        ("l.intensity = scale_cd * select(160.0, 240.0, hazards) * blink;\n            l.color = LT_STROBE_AMBER;", format!("l.intensity = scale_cd * select({:?}, {:?}, hazards) * blink;\n            l.color = LT_LM_AMBER;", s.turn_cd as f32, s.hazard_cd as f32)),
        ("l.intensity = scale_cd * 340.0;\n        l.color = LT_STROBE_WHITE;", format!("l.intensity = scale_cd * {:?};\n        l.color = LT_LM_WHITE;", s.reverse_cd as f32)),
    ] {
        assert_eq!(text.matches(from).count(), 1, "agents_lamps.wgsl: `{from}` once");
        text = text.replace(from, &to);
    }
    text
}

/// (item 6) The lamps the shader shapes from their tables, in `ag_lm_cd`'s order.
pub const SHAPED: [Kind; 7] = [Kind::Tail, Kind::Stop, Kind::TurnFront, Kind::TurnRear, Kind::Reverse, Kind::HighMountedStop, Kind::Warning];

/// A table's intensity on a grid: `h` the degrees off the axis across (the tables are
/// symmetric left to right), `v` up (down negative), `cd` row by row (`v` major).
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub h: Vec<f64>,
    pub v: Vec<f64>,
    pub cd: Vec<f64>,
}

impl Grid {
    /// The grid's intensity at (|h|, v) inside it, bilinear; past its edge the edge's,
    /// fading by `exp(-(dh / 20)^2 - (dv / 10)^2)` with the degrees past it.
    pub fn at(&self, h: f64, v: f64) -> f64 {
        let (nh, nv) = (self.h.len(), self.v.len());
        let h = h.abs();
        let (hc, vc) = (h.clamp(self.h[0], self.h[nh - 1]), v.clamp(self.v[0], self.v[nv - 1]));
        let i = (0..nh - 1).rev().find(|&k| hc >= self.h[k]).unwrap_or(0).min(nh - 2);
        let j = (0..nv - 1).rev().find(|&k| vc >= self.v[k]).unwrap_or(0).min(nv - 2);
        let fh = (hc - self.h[i]) / (self.h[i + 1] - self.h[i]);
        let fv = (vc - self.v[j]) / (self.v[j + 1] - self.v[j]);
        let c = |a: usize, b: usize| self.cd[b * nh + a];
        let lo = c(i, j) + (c(i + 1, j) - c(i, j)) * fh;
        let hi = c(i, j + 1) + (c(i + 1, j + 1) - c(i, j + 1)) * fh;
        let dh = (h - self.h[nh - 1]).max(0.0);
        let dv = (self.v[0] - v).max(0.0) + (v - self.v[nv - 1]).max(0.0);
        (lo + (hi - lo) * fv) * (-(dh / 20.0).powi(2) - (dv / 10.0).powi(2)).exp()
    }
}

/// `kind`'s grid: a node with a test point takes its minimum (left and right of the axis
/// alike, the larger); one without, the minimums
/// either side of it along its row, else its column, by distance, else the nearest points'
/// mean (the warning lamp's: its row falling as H does); all scaled so H-V is the record's design intensity (scaled minimums meet every
/// minimum).
pub fn grid(kind: Kind) -> Grid {
    let lamp = lamps().get(kind);
    let pts: Vec<(f64, f64, f64)> = lamp.points.iter().filter_map(|p| p.min_cd.map(|m| (p.h_deg.abs(), p.v_deg, m))).collect();
    let uniq = |mut s: Vec<f64>| {
        s.sort_by(f64::total_cmp);
        s.dedup();
        s
    };
    let h = uniq(pts.iter().map(|p| p.0).collect());
    let v = uniq(pts.iter().map(|p| p.1).collect());
    // (a node left and right of the axis meets both sides' minimums)
    let at = |a: f64, b: f64| pts.iter().filter(|p| p.0 == a && p.1 == b).map(|p| p.2).reduce(f64::max);
    let between = |line: Vec<(f64, f64)>, x: f64| {
        let lo = line.iter().filter(|p| p.0 < x).max_by(|a, b| a.0.total_cmp(&b.0));
        let hi = line.iter().filter(|p| p.0 > x).min_by(|a, b| a.0.total_cmp(&b.0));
        match (lo, hi) {
            (Some(l), Some(u)) => Some(l.1 + (u.1 - l.1) * (x - l.0) / (u.0 - l.0)),
            _ => None,
        }
    };
    let mut cd = Vec::with_capacity(h.len() * v.len());
    for &b in &v {
        for &a in &h {
            let row = pts.iter().filter(|p| p.1 == b).map(|p| (p.0, p.2)).collect();
            let col = pts.iter().filter(|p| p.0 == a).map(|p| (p.1, p.2)).collect();
            let near = || {
                if kind == Kind::Warning {
                    // (Class C's rows end sooner the farther they lie from H: past a row's last
                    // point, that point's share of H there)
                    let last = pts.iter().filter(|p| p.1 == b).max_by(|p, q| p.0.total_cmp(&q.0)).expect("a row has a point");
                    return last.2 * at(a, 0.0).expect("H has every column") / at(last.0, 0.0).expect("H has every column");
                }
                let d = |p: &&(f64, f64, f64)| (p.0 - a).hypot(p.1 - b);
                let best = pts.iter().map(|p| d(&p)).fold(f64::MAX, f64::min);
                let ties: Vec<f64> = pts.iter().filter(|p| d(p) <= best + 1e-9).map(|p| p.2).collect();
                ties.iter().sum::<f64>() / ties.len() as f64
            };
            cd.push(at(a, b).or_else(|| between(row, a)).or_else(|| between(col, b)).unwrap_or_else(near));
        }
    }
    let raw = Grid { h, v, cd };
    let hv = raw.at(0.0, 0.0);
    let design = lamp.design_cd.unwrap_or_else(|| panic!("car lamps: {kind:?} has no design_cd"));
    Grid { cd: raw.cd.iter().map(|c| c * design / hv).collect(), ..raw }
}

/// (item 6) `kind`'s intensity toward (h, v), cd, as the shader's `ag_lm_cd` gives it:
/// the grid, never under the rear lamps' floor (`REAR_LAMP_FLOOR` of the design, times the
/// cosine off the axis).
pub fn cd_at(kind: Kind, h: f64, v: f64) -> f64 {
    let g = grid(kind);
    let cos = h.to_radians().cos() * v.to_radians().cos();
    g.at(h, v).max(crate::agents::REAR_LAMP_FLOOR * g.at(0.0, 0.0) * cos.max(0.0))
}

/// Texels in a row of the lit-area texture (group 2 binding 17).
pub const AREAS_WIDE: u32 = 256;
/// Texels a model in it (`lamp_areas`).
pub const TEXELS: usize = 3;

/// (item 6) Each vehicle's lit lens per lamp, m^2, measured from its first level of detail:
/// the lamp triangles' area projected along the lamp's axis (rear lamps -z, front +z in the
/// body frame; a triangle facing away gives none), the left and right lamps' mean where a
/// body has both. `TEXELS` texels a model: [tail, stop (its own material; 0 where the tail lens
/// lights for it), rear turn, reverse], [front turn, CHMSL, the CHMSL's lowest point (m up
/// the body), its half width (m)], [the warning lamps' lenses (`--car-materials` marks them):
/// left and right facing ahead, left and right facing back].
///
/// (item 7) The CHMSL is eo-agents `high_stop::find`'s, or the lens `high_stop::add` gave the
/// body: a tail or stop lens on the centre line above every other. It lights with the stop only (agents_draw.wgsl `ag_lm_emit`), not with the tail lamps;
/// its area is not the tail lens's.
pub fn lamp_areas(lib: &eo_agents::library::Library) -> Vec<[f32; 4]> {
    use eo_agents::{CLASS_VEHICLE, M_BRAKE, M_INDICATOR, M_REVERSE, M_TAIL, NO_MESH};
    let mut out = vec![[0.0f32; 4]; lib.models.len() * TEXELS];
    for (mi, model) in lib.models.iter().enumerate() {
        if model.class != CLASS_VEHICLE || model.meshes[0] == NO_MESH {
            continue;
        }
        let Some(mesh) = lib.meshes.get(model.meshes[0] as usize) else { continue };
        // per slot (out's order, flat): the left (x > 0) and right sides' projected area
        let mut acc = [[0.0f64; 2]; 8];
        let mut warning = [0.0f64; 4];
        let first = mesh.first_index as usize;
        let Some(idx) = lib.indices.get(first..first + mesh.index_count as usize) else { continue };
        let chmsl = high_mounted_stop(lib, idx, mesh.base_vertex, model.center[2]);
        if let Some(c) = &chmsl {
            out[mi * TEXELS + 1][1..].copy_from_slice(&[c.area as f32, c.y_min as f32, c.half_width as f32]);
        }
        for (ti, tri) in idx.chunks_exact(3).enumerate() {
            if chmsl.as_ref().is_some_and(|c| c.triangles.contains(&ti)) {
                continue;
            }
            let vert = |k: usize| lib.vertices.get((mesh.base_vertex + tri[k] as i32).max(0) as usize);
            let (Some(a), Some(b), Some(c)) = (vert(0), vert(1), vert(2)) else { continue };
            let Some(mat) = lib.materials.get((a.tag & 0xffff) as usize) else { continue };
            let warns = mat.flags >> eo_agents::vehicles::M_ROLE_SHIFT & 15 == eo_agents::vehicles::ROLE_EMERGENCY;
            if mat.flags & (M_TAIL | M_BRAKE | M_INDICATOR | M_REVERSE) == 0 && !warns {
                continue;
            }
            let p = [a.pos, b.pos, c.pos].map(|q| q.map(f64::from));
            let (e1, e2) = ([0, 1, 2].map(|k| p[1][k] - p[0][k]), [0, 1, 2].map(|k| p[2][k] - p[0][k]));
            let nz = 0.5 * (e1[0] * e2[1] - e1[1] * e2[0]);
            let cz = (p[0][2] + p[1][2] + p[2][2]) / 3.0;
            let front = cz > f64::from(model.center[2]);
            let proj = if front { nz } else { -nz }.max(0.0);
            let side = usize::from((p[0][0] + p[1][0] + p[2][0]) <= 0.0);
            if warns {
                warning[side + 2 * usize::from(nz < 0.0)] += nz.abs();
                continue;
            }
            let mut add = |slot: usize| acc[slot][side] += proj;
            if !front {
                if mat.flags & M_TAIL != 0 {
                    add(0);
                }
                if mat.flags & M_BRAKE != 0 {
                    add(1);
                }
                if mat.flags & M_INDICATOR != 0 {
                    add(2);
                }
                if mat.flags & M_REVERSE != 0 {
                    add(3);
                }
            } else if mat.flags & M_INDICATOR != 0 {
                add(4);
            }
        }
        for (slot, [l, r]) in acc.iter().enumerate().take(5) {
            let per_lamp = if *l > 1e-6 && *r > 1e-6 { 0.5 * (l + r) } else { l + r };
            out[mi * TEXELS + slot / 4][slot % 4] = per_lamp as f32;
        }
        out[mi * TEXELS + 2] = warning.map(|a| a as f32);
    }
    out
}

/// A mesh's high-mounted stop lamp (eo-agents `high_stop::find`), its triangles by index in the
/// mesh's run `idx`.
fn high_mounted_stop(lib: &eo_agents::library::Library, idx: &[u32], base: i32, centre_z: f32) -> Option<HighStop> {
    let tris = idx.chunks_exact(3).enumerate().filter_map(|(ti, tri)| {
        let vert = |k: usize| lib.vertices.get((base + tri[k] as i32).max(0) as usize);
        let (a, b, c) = (vert(0)?, vert(1)?, vert(2)?);
        let mat = lib.materials.get((a.tag & 0xffff) as usize)?;
        Some((ti, [a.pos, b.pos, c.pos], mat.flags))
    });
    eo_agents::automotive::high_stop::find(tris, centre_z)
}

/// (item 6) The lit-area texture's view (group 2 binding 17), with `--car-materials` (the
/// layout's slot exists then, as the glass frames' 21: agents_draw.wgsl declares it only
/// with this switch too, `CAR_LAMP_AREAS`); None without, the layouts as before.
pub fn area_view(d: &wgpu::Device, q: &wgpu::Queue, lib: &eo_agents::library::Library, car_materials: bool) -> Option<wgpu::TextureView> {
    if !car_materials {
        return None;
    }
    let mut texels = lamp_areas(lib);
    let wide = AREAS_WIDE as usize;
    let rows = texels.len().div_ceil(wide).max(1);
    texels.resize(rows * wide, [0.0; 4]);
    let size = wgpu::Extent3d { width: AREAS_WIDE, height: rows as u32, depth_or_array_layers: 1 };
    let tex = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("agent-car-lamp-areas"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    q.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(AREAS_WIDE * 16), rows_per_image: Some(rows as u32) },
        size,
    );
    Some(tex.create_view(&wgpu::TextureViewDescriptor::default()))
}

/// The layout's entry for binding 17 (fragment, an unfilterable float texture).
pub fn area_layout_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 17,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }
}

/// (item 6) The generated part of the cars' shader with the switch (agents.rs `car_wgsl`
/// appends it; nothing without): the day's radiance units per cd/m^2, the rear lamps'
/// floor, and `ag_lm_cd(kind, h, v)`, `SHAPED`'s intensity grids (`grid`, `cd_at`).
pub fn wgsl() -> String {
    if !car_lamp_master() {
        return String::new();
    }
    let list = |v: &[f64]| v.iter().map(|x| format!("{:?}", *x as f32)).collect::<Vec<_>>().join(", ");
    let v3 = |c: [f64; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0] as f32, c[1] as f32, c[2] as f32);
    let mut s = format!(
        "\n// generated by car_lamp_master.rs wgsl (`--car-lamp-master`, CM6 item 6)\nconst AG_LM_DAY_UNITS: f32 = {:.6e};\nconst AG_LM_FLOOR: f32 = {:?};\nconst AG_LM_AREAS_WIDE: u32 = {AREAS_WIDE}u;\nconst AG_LM_AREAS_TEXELS: u32 = {TEXELS}u;\n\
         // the lamps' colours as drawn (the stop, rear turn and reverse records), unit luminance\nconst AG_LM_RED: vec3<f32> = {};\nconst AG_LM_AMBER: vec3<f32> = {};\nconst AG_LM_WHITE: vec3<f32> = {};\n\
         // `ag_car_led`'s pattern's mean over its pitch\nconst AG_LM_LED_MEAN: f32 = {:?};\n",
        1.0 / eo_sky::photometry::lux_per_unit(),
        crate::agents::REAR_LAMP_FLOOR as f32,
        v3(emitted(Kind::Stop, 1.0)),
        v3(emitted(Kind::TurnRear, 1.0)),
        v3(emitted(Kind::Reverse, 1.0)),
        led_mean() as f32,
    );
    // (item 10) the headlamp covers by build cohort, light through against a new cover's
    let (years, tints) = cover_cohorts();
    s += &format!(
        "// (item 10) headlamp covers by build year (car/lamp-cover/headlamp-age): the cohorts' last years, their light through\n\
         // against a new cover's, the year the cars are seen in and the years before a cover yellows\n\
         const AG_LM_COVER_LAST = vec3<f32>({:?}, {:?}, {:?});\nconst AG_LM_COVER = array<vec3<f32>, 3>({}, {}, {});\nconst AG_LM_YEAR_NOW: f32 = {SEEN_YEAR:?};\nconst AG_LM_COVER_ONSET: f32 = {:?};\n",
        years[0] as f32,
        years[1] as f32,
        years[2] as f32,
        v3(tints[0]),
        v3(tints[1]),
        v3(tints[2]),
        cover_onset() as f32,
    );
    s += &Warning::records().wgsl("AG");
    let mut cases = String::new();
    for (k, &kind) in SHAPED.iter().enumerate() {
        let g = grid(kind);
        let (nh, nv) = (g.h.len(), g.v.len());
        s += &format!(
            "// {kind:?}: FMVSS 108's minimums x {:.4}\nfn ag_lm_grid_{k}(h0: f32, v: f32) -> f32 {{\n    var hs = array<f32, {nh}>({});\n    var vs = array<f32, {nv}>({});\n    var cd = array<f32, {}>({});\n    let h = abs(h0);\n    let hc = clamp(h, hs[0], hs[{}]);\n    let vc = clamp(v, vs[0], vs[{}]);\n    var i = 0u;\n    for (var k = 1u; k < {}u; k = k + 1u) {{\n        if (hc >= hs[k]) {{\n            i = k;\n        }}\n    }}\n    var j = 0u;\n    for (var k = 1u; k < {}u; k = k + 1u) {{\n        if (vc >= vs[k]) {{\n            j = k;\n        }}\n    }}\n    let fh = (hc - hs[i]) / (hs[i + 1u] - hs[i]);\n    let fv = (vc - vs[j]) / (vs[j + 1u] - vs[j]);\n    let lo = mix(cd[j * {nh}u + i], cd[j * {nh}u + i + 1u], fh);\n    let hi = mix(cd[(j + 1u) * {nh}u + i], cd[(j + 1u) * {nh}u + i + 1u], fh);\n    let dh = max(h - hs[{}], 0.0) / 20.0;\n    let dv = (max(vs[0] - v, 0.0) + max(v - vs[{}], 0.0)) / 10.0;\n    return mix(lo, hi, fv) * exp(-dh * dh - dv * dv);\n}}\n",
            g.at(0.0, 0.0) / grid_hv_min(kind),
            list(&g.h),
            list(&g.v),
            nh * nv,
            list(&g.cd),
            nh - 1,
            nv - 1,
            nh - 1,
            nv - 1,
            nh - 1,
            nv - 1,
        );
        cases += &format!("        case {k}u: {{\n            i = ag_lm_grid_{k}(h, v);\n            design = {:?};\n        }}\n", g.at(0.0, 0.0) as f32);
    }
    s += &format!(
        "/// A signal lamp's intensity toward (h, v) degrees off its axis (across, up), cd: its table's grid,\n/// never under the floor's share of its design times the cosine off the axis.\nfn ag_lm_cd(kind: u32, h: f32, v: f32) -> f32 {{\n    var i = 0.0;\n    var design = 0.0;\n    switch kind {{\n{cases}        default: {{}}\n    }}\n    return max(i, AG_LM_FLOOR * design * max(cos(radians(h)) * cos(radians(v)), 0.0));\n}}\n"
    );
    s
}

/// The table's own H-V minimum (the grid's scale is the design over it).
fn grid_hv_min(kind: Kind) -> f64 {
    lamps().get(kind).points.iter().find(|p| p.h_deg == 0.0 && p.v_deg == 0.0).and_then(|p| p.min_cd).unwrap_or(1.0)
}

/// (item 10) The year the street's cars are seen in (the build years' stand-in counts back
/// from it).
pub const SEEN_YEAR: f64 = 2026.0;

fn age_numbers(name: &str) -> Vec<f64> {
    let r = lamps().set.get("car/lamp-cover/headlamp-age").expect("the age record");
    r.age.get(name).and_then(|p| p.value.components().ok()).unwrap_or_else(|| panic!("car/lamp-cover/headlamp-age: {name}"))
}

fn cover_number(name: &str) -> f64 {
    let r = lamps().set.get("car/lamp-cover/headlamp-age").expect("the age record");
    r.param(name).and_then(|p| p.number()).unwrap_or_else(|e| panic!("car/lamp-cover/headlamp-age: {e:#}"))
}

/// The record's cohorts (Pupovac, Roppel and Helmig 2025): each one's last build year and
/// its covers' light through (eo-agents `aged_cover_tint`, the loss in blue) over a new
/// cover's, per channel.
pub fn cover_cohorts() -> ([f64; 3], [[f64; 3]; 3]) {
    let years = age_numbers("cohort_build_years");
    let (t, yi) = (age_numbers("cohort_transmittance"), age_numbers("cohort_yellowness"));
    let new = car_lamps::aged_cover_tint(cover_number("transmittance_new"), cover_number("yellowness_new"));
    let tint = |k: usize| {
        let c = car_lamps::aged_cover_tint(t[k], yi[k]);
        [0, 1, 2].map(|i| c[i] / new[i])
    };
    ([years[1], years[3], years[5]], [tint(0), tint(1), tint(2)])
}

/// Years before a cover yellows: AAA's five (2018: five years, plus or minus two).
pub fn cover_onset() -> f64 {
    let y = age_numbers("yellowing_onset_years");
    0.5 * (y[0] + y[1])
}

/// The mean of agents_draw.wgsl `ag_car_led`'s pattern, `0.25 + 2.4 led` with `led` a disc
/// fading from 0.2 to 0.38 of the pitch from each cell's centre, over a cell.
pub fn led_mean() -> f64 {
    let n = 400;
    let smooth = |a: f64, b: f64, x: f64| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            let (x, y) = ((i as f64 + 0.5) / n as f64 - 0.5, (j as f64 + 0.5) / n as f64 - 0.5);
            sum += 0.25 + 2.4 * (1.0 - smooth(0.2, 0.38, x.hypot(y)));
        }
    }
    sum / (n * n) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The measured colours are J578's and outside Rec. 709 (plan 6.2's figures); the
    /// colours drawn keep today's luminance, have no negative part, sit on Rec. 709's edge
    /// at the measured colour's Oklab hue, and are the records' `chromaticity_xy_rec709`.
    /// A turn or reversing lamp lights the road, never the body it is set in: its light has a cone
    /// that opens away from the car, and everything that shapes a frame light takes that cone.
    #[test]
    fn signal_lamps_light_away_from_their_car() {
        let lamps = include_str!("agents_lamps.wgsl");
        let spill = include_str!("sky_lights.wgsl");
        let spill = &spill[spill.find("fn lt_car_signal_spill(").unwrap()..];
        assert_eq!(lamps.matches("l.cos_outer = 0.0;").count(), 2, "the turn and the reversing lamps");
        assert!(spill.contains("l.cos_outer = 0.0;"));
        for (name, text) in [
            ("agents_draw", include_str!("agents_draw.wgsl")),
            ("agents_contact", include_str!("agents_contact.wgsl")),
            ("people_hero_common", include_str!("people_hero_common.wgsl")),
            ("sky_light", include_str!("sky_light.wgsl")),
        ] {
            assert!(text.contains("if (li.kind >= 2u) {"), "{name}.wgsl: kind 2 by its cone");
        }
    }

    #[test]
    fn car_lamp_master_colours_come_from_the_records() {
        use eo_agents::car_lamps::{REC709, oklab, oklab_hue};
        let l = lamps();
        for (kind, today) in [(Kind::Stop, [1.0, 0.012, 0.004]), (Kind::TurnRear, [1.0, 0.32, 0.0]), (Kind::Tail, [1.0, 0.012, 0.004])] {
            let lamp = l.get(kind);
            assert!(l.inside(lamp.colour, lamp.xy), "{kind:?}: measured {:?} J578", lamp.xy);
            let measured = lamp.rec709_unit();
            assert!(measured[2] < 0.0, "{kind:?} {measured:?}: J578 red and amber lie outside Rec. 709");
            let c = emitted(kind, luminance(today));
            // (the primaries' own Y row against BT.709's rounded weights: within 1e-4)
            assert!((luminance(c) / luminance(today) - 1.0).abs() < 1e-3, "{kind:?} {c:?}");
            let top = c.iter().cloned().fold(0.0, f64::max);
            assert!(c.iter().all(|&v| v >= 0.0) && c.iter().cloned().fold(f64::MAX, f64::min) < 1e-9 * top, "{kind:?} {c:?}: on Rec. 709's edge");
            let ((hc, cc), (hm, cm)) = (oklab_hue(c), oklab_hue(measured));
            let (lc, lm) = (oklab(c)[0], oklab(measured)[0]);
            assert!((hc - hm).abs() < 1e-3 && cc / lc < cm / lm, "{kind:?}: drawn at the measured Oklab hue {hm} with less chroma ({hc} {cc} {cm})");
            let rec = l.set.get(kind.id()).and_then(|r| r.param("chromaticity_xy_rec709").ok()).and_then(|p| p.value.components().ok()).expect("the record names the colour drawn");
            let xy = REC709.xy(c);
            assert!((xy[0] - rec[0]).abs() < 5e-4 && (xy[1] - rec[1]).abs() < 5e-4, "{kind:?}: drawn {xy:?}, record {rec:?}");
        }
        // white is drawn as measured
        let w = l.get(Kind::Reverse);
        assert_eq!(w.rec709_drawn().map(|v| (v * 1e9).round()), w.rec709_unit().map(|v| (v * 1e9).round()));
        // plan 6.2's figures: red (1, -0.034, -0.016), amber (1, 0.206, -0.045) at R = 1
        let r = l.get(Kind::Stop).rec709();
        let a = l.get(Kind::TurnRear).rec709();
        assert!((r[1] + 0.034).abs() < 2e-3 && (r[2] + 0.016).abs() < 2e-3, "{r:?}");
        assert!((a[1] - 0.206).abs() < 2e-3 && (a[2] + 0.045).abs() < 2e-3, "{a:?}");
    }

    /// (item 6) The shader's intensity (`ag_lm_cd`, generated by `wgsl`) run on the GPU at
    /// every test point of every shaped lamp's table: at least the point's minimum, at most
    /// its maximum where it has one, H-V at the design intensity, the CPU mirror (`cd_at`)
    /// within 1e-4; and past the table it falls, never under the floor.
    #[test]
    fn car_lamp_master_intensity_meets_every_table_point() {
        let generated = with_car_lamp_master(true, wgsl);
        assert!(with_car_lamp_master(false, wgsl).is_empty(), "off: nothing generated");
        let mut cases: Vec<(usize, Kind, f64, f64, Option<f64>, Option<f64>)> = vec![];
        for (k, &kind) in SHAPED.iter().enumerate() {
            for p in &lamps().get(kind).points {
                cases.push((k, kind, p.h_deg, p.v_deg, p.min_cd, p.max_cd));
            }
            // past the table: off to the side and below, and behind the lens
            for (h, v) in [(60.0, 0.0), (0.0, -40.0), (89.0, 0.0)] {
                cases.push((k, kind, h, v, None, None));
            }
        }
        let n = cases.len();
        let list = cases.iter().map(|c| format!("vec3f({}.0, {:?}, {:?})", c.0, c.2 as f32, c.3 as f32)).collect::<Vec<_>>().join(", ");
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;\n{generated}\n@compute @workgroup_size(1)\nfn furnace(@builtin(global_invocation_id) id: vec3u) {{\n    let c = array<vec3f, {n}>({list})[id.x];\n    results[2u * id.x] = vec4f(ag_lm_cd(u32(c.x), c.y, c.z), 0., 0., 0.);\n    results[2u * id.x + 1u] = vec4f(c, 0.);\n}}\n"
        );
        let Some(cells) = crate::metal_energy_tests::read_grid(src, n as u32, 1) else { return };
        for (i, &(_, kind, h, v, min, max)) in cases.iter().enumerate() {
            let got = f64::from(cells[i][0]);
            let cpu = cd_at(kind, h, v);
            assert!((got - cpu).abs() <= 1e-4 * cpu.max(1.0), "{kind:?} ({h}, {v}): shader {got}, mirror {cpu}");
            if let Some(m) = min {
                assert!(got >= m * (1.0 - 1e-5), "{kind:?} ({h}, {v}): {got} cd under the table's minimum {m}");
            }
            if let Some(m) = max {
                assert!(got <= m * (1.0 + 1e-5), "{kind:?} ({h}, {v}): {got} cd over the table's maximum {m}");
            }
            if h == 0.0 && v == 0.0 {
                let design = lamps().get(kind).design_cd.unwrap();
                assert!((got / design - 1.0).abs() < 1e-5, "{kind:?}: H-V {got}, design {design}");
            }
            if min.is_none() && max.is_none() {
                let edge = grid(kind);
                let floor = crate::agents::REAR_LAMP_FLOOR * edge.at(0.0, 0.0) * (h.to_radians().cos() * v.to_radians().cos()).max(0.0);
                assert!(got >= floor * (1.0 - 1e-5) && got < edge.at(0.0, 0.0), "{kind:?} ({h}, {v}): {got} past the table");
            }
        }
        for &kind in &SHAPED {
            let g = grid(kind);
            eprintln!("car lamp master {kind:?}: grid h {:?} v {:?}, H-V {:.1} cd, x{:.3} of the table's minimums", g.h, g.v, g.at(0.0, 0.0), g.at(0.0, 0.0) / grid_hv_min(kind));
        }
        eprintln!("car lamp master: ag_car_led's mean {:.4}", led_mean());
    }

    /// (item 4) The colour map is made where the records are read: the switch leaves the
    /// resolve's text alone (every view runs it).
    #[test]
    fn car_lamp_master_leaves_the_resolve_alone() {
        let pick = |on| with_car_lamp_master(on, || crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl")));
        assert!(pick(true) == pick(false));
    }

    #[test]
    fn car_lamp_master_rear_set_is_the_records() {
        let r = Rear::records();
        assert_eq!((r.tail_cd, r.stop_cd, r.lens_m2), (8.0, 100.0, 0.0125));
        assert_eq!((r.tail_cd, r.stop_cd, r.lens_m2), (crate::agents::TAIL_LAMP_CD, crate::agents::STOP_LAMP_CD, crate::agents::REAR_LAMP_LENS_M2), "agents.rs's set is the records'");
        let legacy = Rear { tail_cd: 10.0, stop_cd: 120.0, lens_m2: 0.03, red: [1.0; 3] };
        assert_eq!(rear(legacy), legacy, "off: the caller's own set");
    }

    /// A rear lamp lights the street the same in the traced samplers as in sky_light.wgsl: by
    /// its lobe. Off, the samplers' text and the lists' cone are as before.
    #[test]
    fn car_lamp_master_rear_lamps_light_by_their_lobe() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let line = "if (li.kind == NT_REAR_KIND) { shape = nt_lobe(-l, li.dir, NT_REAR_V, NT_REAR_H); }";
        assert!(crate::wgsl!("sky_light.wgsl").contains("shape = nt_lobe(-l, li.dir, select(NT_REAR_V, NT_SIGNAL_V, sig), select(NT_REAR_H, NT_SIGNAL_H, sig))"), "the raster path's");
        for f in [ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE }, ShaderFeatures { restir_di: true, ..ShaderFeatures::ALL }] {
            for (name, source) in [("restir_di", crate::restir_di::shader_source as fn() -> String), ("rt_restir_di", crate::rt_restir_di::shader_source)] {
                let text = |on| with_car_lamp_master(on, || with_shader_features(f, source));
                let (on, off) = (text(true), text(false));
                assert!(on.contains(line) && !off.contains(line), "{name}");
                for src in [&on, &off] {
                    let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
                }
            }
        }
        assert_eq!(with_car_lamp_master(false, rear_cone_deg), (20.0, 70.0), "off: the cone as before");
        let gather = with_car_lamp_master(true, crate::sky::lamp_units_wgsl);
        assert!(gather.contains("const RL_INNER_DEG: f32 = 0.00;") && gather.contains("const RL_OUTER_DEG: f32 = 20.04;"));
    }

    /// On the ground 2 m behind a braking car: under half a lux, where a street lamp gives
    /// about ten. The wide cone gave as much as the street lamp.
    #[test]
    fn car_lamp_master_a_stop_lamp_barely_lights_the_ground() {
        let (back, high) = (2.0f64, 0.85f64);
        let d2 = back * back + high * high;
        let lux = |share: f64| Rear::records().stop_cd * share / d2 * high / d2.sqrt();
        let to = [0.0, -high / d2.sqrt(), back / d2.sqrt()];
        let cone = |(inner, outer): (f64, f64)| {
            let (i, o) = (inner.to_radians().cos(), outer.to_radians().cos());
            let t = ((to[2] - o) / (i - o)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let lobe = lux(eo_sky::lights::REAR_LOBE.share(to, [0.0, 0.0, 1.0]));
        assert!(lobe > 0.1 && lobe < 0.5, "{lobe} lx");
        assert!(lux(cone(with_car_lamp_master(false, rear_cone_deg))) > 7.0, "the wide cone's");
        assert!(lux(cone(with_car_lamp_master(true, rear_cone_deg))) < 0.5, "the new cone's");
    }

    /// The roof warning lamps from California's rule (car/lamp/warning): Class C's 600, 1500 and
    /// 300 cd, two flashes a second lit half the time, the sides in turn; the grid meets every
    /// point of the table and falls past it; the light list's lobe stays close to the table's
    /// own fall to the sides, and its text runs. Off, no text of theirs is there.
    #[test]
    fn car_lamp_master_warning_lamps_are_class_c() {
        let w = Warning::records();
        assert_eq!((w.red_cd, w.yellow_cd, w.blue_cd, w.hz, w.lit), (600.0, 1500.0, 300.0, 2.0, 0.5));
        assert!(w.blue.iter().all(|&c| c >= 0.0) && w.blue[2] > 5.0 * w.blue[0].max(w.blue[1]) && (luminance(w.blue) - 1.0).abs() < 1e-9, "{:?}", w.blue);
        let g = grid(Kind::Warning);
        for p in &lamps().get(Kind::Warning).points {
            assert!((g.at(p.h_deg, p.v_deg) - p.min_cd.unwrap()).abs() < 1e-6, "{p:?}: {}", g.at(p.h_deg, p.v_deg));
        }
        for (h, v) in [(10.0, 10.0), (20.0, 10.0), (30.0, 5.0), (30.0, -10.0)] {
            assert!(g.at(h, v) <= g.at(h, v / 2.0) && g.at(h, v) > 0.0, "({h}, {v}): {} cd", g.at(h, v));
        }
        for h in [5.0f64, 10.0, 20.0, 30.0] {
            let (s, c) = h.to_radians().sin_cos();
            let (lobe, table) = (eo_sky::lights::REAR_LOBE.share([s, 0.0, c], [0.0, 0.0, 1.0]), g.at(h, 0.0) / g.at(0.0, 0.0));
            eprintln!("warning lamp {h} deg across: lobe {lobe:.3}, table {table:.3}");
            assert!((lobe - table).abs() < 0.12, "{h} deg: the lobe {lobe}, the table {table}");
        }
        let src = crate::wgsl!("agents_lamps.wgsl");
        let on = with_car_lamp_master(true, || signal_lights_wgsl(src));
        assert!(on.contains("lt_lm_warning_right(t, stagger") && !on.contains("1850.0") && !on.contains("fract(t * 2.5"));
        assert!(!with_car_lamp_master(false, || signal_lights_wgsl(src)).contains("lt_lm_"));
        let pick = crate::wgsl!("sky_streaks.wgsl");
        assert_eq!(with_car_lamp_master(false, || streaks_wgsl(pick)), pick);
        assert!(with_car_lamp_master(true, || streaks_wgsl(pick)).contains("l.size != LT_LM_WARN_M2"));
        let rear = Rear::records().lens_m2;
        assert_ne!((w.lens_m2 as f32, w.lens_m2 as f32), (rear as f32, eo_sky::lights::REAR_LENS_AREA_M2 as f32), "the size tells them apart");
    }

    /// (item 9) The light list's turn, hazard and reversing lights: the records' design
    /// intensities in their drawn colours with the switch; off, the text unchanged.
    #[test]
    fn car_lamp_master_signal_lights_are_the_records() {
        let src = crate::wgsl!("agents_lamps.wgsl");
        assert_eq!(with_car_lamp_master(false, || signal_lights_wgsl(src)), src, "off: the text as it is");
        let on = with_car_lamp_master(true, || signal_lights_wgsl(src));
        let s = SignalLights::records();
        let l = lamps();
        assert_eq!(s.turn_cd, l.number(Kind::TurnRear, "design_cd"));
        assert_eq!((s.hazard_cd, s.reverse_cd), (2.0 * s.turn_cd, 2.0 * l.number(Kind::Reverse, "design_cd")));
        assert!(s.amber == emitted(Kind::TurnRear, 1.0) && s.white == emitted(Kind::Reverse, 1.0));
        for x in [s.turn_cd, s.hazard_cd, s.reverse_cd] {
            assert!(on.contains(&format!("{:?}", x as f32)), "{x} cd in the light list");
        }
        assert!(!on.contains("select(160.0, 240.0, hazards)") && !on.contains("scale_cd * 340.0"));
        eprintln!("car lamp master light list: turn {} cd, hazards {} cd, reversing {} cd (were 160, 240, 340)", s.turn_cd, s.hazard_cd, s.reverse_cd);
    }

    /// (item 10) The covers by build cohort: each lets less light through than a new one,
    /// blue least; the 2002-2006 cohort (YI 25) is the yellowest.
    #[test]
    fn car_lamp_master_covers_yellow_by_cohort() {
        let (years, tints) = cover_cohorts();
        assert_eq!(years, [2001.0, 2006.0, 2018.0]);
        let yellow = |t: [f64; 3]| 1.0 - t[2] / t[1];
        for (y, t) in years.iter().zip(&tints) {
            assert!(t.iter().all(|&c| c > 0.0 && c <= 1.0) && t[2] < t[1] && (t[0] - t[1]).abs() < 1e-9, "{y}: {t:?}");
            eprintln!("car lamp master covers built to {y}: light through {t:.3?} of a new cover's");
        }
        assert!(yellow(tints[1]) > yellow(tints[0]) && yellow(tints[0]) > yellow(tints[2]));
        assert_eq!(cover_onset(), 5.0);
    }
}
