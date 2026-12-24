//! Where the game is slow (`--slow-spots`): the rule that turns a run of
//! frames over the limit into one record, and the record itself. The window
//! that draws fills the record in and a worker writes it as a `[PERF:SLOW]`
//! line in the performance log (`native/tools/slow_spots.py` reads them).
//! Processor only: nothing here touches the card, the clock or a file.

use glam::Vec3;
use serde_json::{Value, json};

use crate::hitch;

/// When a place is slow, and when the same one is worth saying again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// Graphics or processor time of a frame, ms (`--slow-spots-ms`).
    pub limit_ms: f64,
    /// Frames over the limit in a row before a record.
    pub frames: u32,
    /// Another record needs the eye this far from the last one's...
    pub move_m: f32,
    /// ...or the view turned this far from it.
    pub turn_deg: f32,
    /// At most one record in this many seconds.
    pub gap_s: f64,
}

impl Default for Rule {
    fn default() -> Self {
        Self { limit_ms: 10.0, frames: 30, move_m: 40.0, turn_deg: 45.0, gap_s: 10.0 }
    }
}

/// `--slow-spots` (`--no-slow-spots` wins when later) and `--slow-spots-ms MS`.
/// `None`: off.
pub fn rule_from_args(args: &[String]) -> Option<Rule> {
    let mut rule = Rule::default();
    let mut on = false;
    for (i, a) in args.iter().enumerate() {
        match a.as_str() {
            "--slow-spots" => on = true,
            "--no-slow-spots" => on = false,
            "--slow-spots-ms" => {
                if let Some(ms) = args.get(i + 1).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0) {
                    rule.limit_ms = ms;
                }
            }
            _ => {}
        }
    }
    on.then_some(rule)
}

/// The frame of a record's `eye` and `target`, the one `earth_ab.py --eye`
/// takes: the city's plan, x east, y up, z south, metres.
pub const CITY_PLAN: &str = "city_plan";
/// A planet view's eye: `earth_ab.py` cannot go there.
pub const PLANET: &str = "planet";

/// The point a record names as looked at: 20 m along the view.
pub fn target_of(eye: Vec3, forward: Vec3) -> Vec3 {
    eye + forward * 20.0
}

/// One frame as the rule sees it.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// Seconds on any steady clock.
    pub t_s: f64,
    pub eye: Vec3,
    pub forward: Vec3,
    /// The render thread's time on a processor.
    pub cpu_ms: f64,
    /// A recent frame's graphics time, when this run takes stamps.
    pub gpu_ms: Option<f64>,
    pub phases: [f64; hitch::PHASES],
}

/// The means of the frames that made a record.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub frames: u32,
    pub cpu_ms: f64,
    pub gpu_ms: Option<f64>,
    /// How far the slower of the two was over the limit.
    pub over_ms: f64,
    pub phases: [f64; hitch::PHASES],
}

#[derive(Debug, Default)]
struct Sums {
    frames: u32,
    cpu: f64,
    gpu: f64,
    gpu_frames: u32,
    over: f64,
    phases: [f64; hitch::PHASES],
}

/// The rule over a stream of frames. Fixed size: nothing is allocated.
#[derive(Debug)]
pub struct Watch {
    rule: Rule,
    sums: Sums,
    /// The last record's eye, view and time.
    last: Option<(Vec3, Vec3, f64)>,
}

impl Watch {
    pub fn new(rule: Rule) -> Self {
        Self { rule, sums: Sums::default(), last: None }
    }

    pub fn rule(&self) -> Rule {
        self.rule
    }

    /// Another limit while running: the run so far was judged by the old one.
    pub fn set_limit(&mut self, ms: f64) {
        if ms != self.rule.limit_ms {
            self.rule.limit_ms = ms;
            self.sums = Sums::default();
        }
    }

    /// `Some` when this frame ends a run that is worth a record.
    pub fn frame(&mut self, f: &Frame) -> Option<Run> {
        let worst = f.gpu_ms.map_or(f.cpu_ms, |g| g.max(f.cpu_ms));
        // (a time that is not a number is not over)
        if !(worst > self.rule.limit_ms) {
            self.sums = Sums::default();
            return None;
        }
        let s = &mut self.sums;
        s.frames += 1;
        s.cpu += f.cpu_ms;
        if let Some(g) = f.gpu_ms {
            s.gpu += g;
            s.gpu_frames += 1;
        }
        s.over += worst - self.rule.limit_ms;
        for (a, b) in s.phases.iter_mut().zip(f.phases) {
            *a += b;
        }
        if s.frames < self.rule.frames {
            return None;
        }
        let s = std::mem::take(&mut self.sums);
        if let Some((eye, forward, t)) = self.last {
            let turned = forward.angle_between(f.forward).to_degrees();
            if f.t_s - t < self.rule.gap_s || (eye.distance(f.eye) <= self.rule.move_m && !(turned > self.rule.turn_deg)) {
                return None;
            }
        }
        self.last = Some((f.eye, f.forward, f.t_s));
        let n = s.frames as f64;
        Some(Run {
            frames: s.frames,
            cpu_ms: s.cpu / n,
            gpu_ms: (s.gpu_frames > 0).then(|| s.gpu / s.gpu_frames as f64),
            over_ms: s.over / n,
            phases: s.phases.map(|v| v / n),
        })
    }
}

/// The graphics stamps of one recent frame.
#[derive(Clone, Debug)]
pub struct Stamps {
    pub total_ms: f64,
    pub serial_ms: f64,
    /// The stamped passes that ran.
    pub passes: Vec<(&'static str, f64)>,
}

/// One slow place: everything needed to go back to it and to say why.
#[derive(Clone, Debug)]
pub struct Record {
    pub run: Run,
    pub limit_ms: f64,
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub hour: f64,
    pub weather: &'static str,
    pub size: [u32; 2],
    pub commit: &'static str,
    /// The switches the game was started with.
    pub launch: Vec<String>,
    /// Live switches changed since the first watched frame.
    pub changed: Vec<(&'static str, bool)>,
    pub stamps: Option<Stamps>,
    /// What the record could not take, and why.
    pub missing: Vec<&'static str>,
    /// Counts the game had read back already.
    pub counts: Value,
    pub loading: bool,
    /// The frame `eye` and `target` are in: `CITY_PLAN` or `PLANET`.
    pub coords: &'static str,
}

fn round(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

impl Record {
    pub fn json(&self) -> Value {
        let at = |v: Vec3| json!([round(v.x as f64), round(v.y as f64), round(v.z as f64)]);
        let phases: serde_json::Map<String, Value> = hitch::PHASE_NAMES
            .iter()
            .zip(self.run.phases)
            .filter(|(_, ms)| *ms >= 0.005)
            .map(|(name, ms)| (name.to_string(), json!(round(ms))))
            .collect();
        json!({
            "over_ms": round(self.run.over_ms), "limit_ms": self.limit_ms, "frames": self.run.frames,
            "cpu_ms": round(self.run.cpu_ms), "gpu_ms": self.run.gpu_ms.map(round),
            "eye": at(self.eye), "target": at(self.target), "fov_deg": round(self.fov_deg as f64),
            "hour": round(self.hour), "weather": self.weather, "size": self.size, "commit": self.commit,
            "launch": self.launch,
            "changed": self.changed.iter().map(|&(n, v)| (n.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "cpu_phases_ms": phases,
            "gpu": self.stamps.as_ref().map(|s| json!({
                "total_ms": round(s.total_ms), "serial_ms": round(s.serial_ms),
                "passes_ms": s.passes.iter().map(|&(n, ms)| (n.to_string(), json!(round(ms)))).collect::<serde_json::Map<_, _>>(),
            })),
            "missing": self.missing, "counts": self.counts, "loading": self.loading, "coords": self.coords,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(t_s: f64, x: f32, cpu_ms: f64, gpu_ms: Option<f64>) -> Frame {
        Frame { t_s, eye: Vec3::new(x, 2.0, 0.0), forward: Vec3::NEG_Z, cpu_ms, gpu_ms, phases: [0.0; hitch::PHASES] }
    }

    fn rule() -> Rule {
        Rule { frames: 3, ..Rule::default() }
    }

    /// `n` frames 16 ms apart from `t`; how many records they made.
    fn drive(w: &mut Watch, t: f64, n: u32, x: f32, gpu: f64) -> usize {
        (0..n).filter(|&i| w.frame(&frame(t + i as f64 * 0.016, x, 1.0, Some(gpu))).is_some()).count()
    }

    #[test]
    fn slow_spots_need_the_whole_run() {
        let mut w = Watch::new(rule());
        assert_eq!(drive(&mut w, 0.0, 2, 0.0, 20.0), 0);
        assert_eq!(drive(&mut w, 1.0, 1, 0.0, 5.0), 0, "a frame under the limit ends the run");
        assert_eq!(drive(&mut w, 2.0, 2, 0.0, 20.0), 0);
        let run = w.frame(&frame(3.0, 0.0, 4.0, Some(26.0))).expect("the third in a row");
        assert_eq!((run.frames, run.cpu_ms, run.gpu_ms, run.over_ms), (3, 2.0, Some(22.0), 12.0));
        // the limit itself is not over it, processor time counts alone, and no stamps is no graphics time
        let mut w = Watch::new(rule());
        assert!((0..9).all(|i| w.frame(&frame(i as f64, 0.0, 10.0, None)).is_none()));
        let run = (0..3).filter_map(|i| w.frame(&frame(i as f64, 0.0, 12.0, None))).next().expect("processor time");
        assert_eq!((run.gpu_ms, run.over_ms), (None, 2.0));
    }

    #[test]
    fn slow_spots_say_a_place_once() {
        let mut w = Watch::new(rule());
        assert_eq!(drive(&mut w, 0.0, 3, 0.0, 20.0), 1);
        assert_eq!(drive(&mut w, 100.0, 30, 39.0, 20.0), 0, "39 m is the same place, however long");
        assert_eq!(drive(&mut w, 200.0, 3, 41.0, 20.0), 1);
        assert_eq!(drive(&mut w, 205.0, 3, 200.0, 20.0), 0, "one record in ten seconds");
        assert_eq!(drive(&mut w, 211.0, 3, 200.0, 20.0), 1);
        let turned = |w: &mut Watch, t: f64, deg: f32| {
            let f = Frame { forward: glam::Quat::from_rotation_y(deg.to_radians()) * Vec3::NEG_Z, ..frame(t, 200.0, 20.0, None) };
            (0..3).filter(|_| w.frame(&f).is_some()).count()
        };
        assert_eq!(turned(&mut w, 300.0, 40.0), 0, "the same view");
        assert_eq!(turned(&mut w, 400.0, 90.0), 1, "another view");
    }

    #[test]
    fn slow_spots_are_off_unless_asked() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(rule_from_args(&args(&["--play", "--perf-log"])), None);
        assert_eq!(rule_from_args(&args(&["--slow-spots-ms", "8"])), None, "a limit alone turns nothing on");
        assert_eq!(rule_from_args(&args(&["--slow-spots", "--no-slow-spots"])), None);
        assert_eq!(rule_from_args(&args(&["--slow-spots"])), Some(Rule::default()));
        assert_eq!(rule_from_args(&args(&["--slow-spots", "--slow-spots-ms", "16.6"])).map(|r| r.limit_ms), Some(16.6));
    }

    #[test]
    fn slow_spots_take_a_new_limit_live() {
        let mut w = Watch::new(rule());
        assert_eq!(drive(&mut w, 0.0, 2, 0.0, 20.0), 0);
        w.set_limit(10.0);
        assert_eq!(drive(&mut w, 1.0, 1, 0.0, 20.0), 1, "the same limit keeps the run");
        assert_eq!(drive(&mut w, 100.0, 2, 90.0, 20.0), 0);
        w.set_limit(8.0);
        assert_eq!(drive(&mut w, 101.0, 2, 90.0, 20.0), 0, "a new limit starts the run again");
        assert_eq!(drive(&mut w, 102.0, 1, 90.0, 20.0), 1);
    }

    /// The line the tool and the MCP read (printed with `--nocapture`).
    #[test]
    fn slow_spots_record_names_the_place() {
        let mut phases = [0.0; hitch::PHASES];
        phases[hitch::Phase::Encode as usize] = 3.1;
        phases[hitch::Phase::Finish as usize] = 1.4;
        let record = Record {
            run: Run { frames: 30, cpu_ms: 6.2, gpu_ms: Some(24.5), over_ms: 14.5, phases },
            limit_ms: 10.0,
            eye: Vec3::new(1530.0, 4.0, -360.0),
            target: Vec3::new(1500.0, 3.0, -380.0),
            fov_deg: 60.0,
            hour: 14.5,
            weather: "clear",
            size: [1920, 1080],
            commit: "0123abc",
            launch: vec!["--play".into(), "--slow-spots".into()],
            changed: vec![("fog", false)],
            stamps: Some(Stamps { total_ms: 24.5, serial_ms: 22.0, passes: vec![("city", 7.5), ("shadow_depth", 3.25), ("water_and_glass", 6.0)] }),
            missing: vec!["only the stamped passes are listed; the rest is inside gpu_ms"],
            counts: json!({"lamps": 812, "clusters": {"visible": 40210, "triangles": 5120000}}),
            loading: false,
            coords: CITY_PLAN,
        };
        let v = record.json();
        assert_eq!((&v["over_ms"], &v["coords"]), (&json!(14.5), &json!("city_plan")));
        assert_eq!(v["eye"], json!([1530.0, 4.0, -360.0]));
        assert_eq!(v["gpu"]["passes_ms"]["city"], 7.5);
        assert_eq!(v["cpu_phases_ms"], json!({"encode": 3.1, "finish": 1.4}));
        let line = v.to_string();
        assert!(line.len() < 8000 && !line.contains('\n'), "the MCP reader drops longer lines");
        println!("+  12.000s [PERF:SLOW] {line}");
    }
}
