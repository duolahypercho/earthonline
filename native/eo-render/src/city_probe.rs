//! Optional live High early city diagnostic. No class omissions or extra culls.
//! EO_LAB_CITY_PROBE=unsplit|split|timed or cycle (32 frames per mode).
//! EO_LAB_CITY_PROBE_COPY=1 also snapshots commands and early attachments
//! every 32nd frame. Exclude the copy and its later CPU poll from timings.
//! With EO_LAB_CITY_PROBE=vt, alternate original frames and an additional
//! early no-feedback draw before the original, only while the scans are off.
//! "vt-null" runs that same protocol with the original pipeline twice.
//! "vt-split" compares separate request and shading draws only after VT
//! activates. It copies every eighth frame to cover each mask in turn.
//! "vt-writer-cost" with --vt-split-feedback and COPY=1 compares two
//! private per-class redraws with the true global 119 draw still in place.
//! Counter/table readbacks are required every pair. Attachment snapshots
//! run only on flagged pairs. Exclude copies and their later poll frames.
//! For this same mode, EO_LAB_VT_BATCH=street-compare keeps every writer and
//! checks weighted feedback on each pair. EO_LAB_VT_BATCH=street-abba without
//! COPY uses 24-frame blocks of full draws with no private redraws.
//! EO_LAB_SCALP_TIMES=1 with unsplit or vt-writer-cost timestamps
//! the existing post-resolve measured scalp pass and reports actual draws.
//! With coverage + COPY=1, snapshot static raster and VT ownership
//! using the existing early draw. The submitted kit route audit also
//! copies the bounded late opaque commands. Regional frames remain absent.
//! EO_LAB_CITY_PROBE_SHADED=1 adds a face-key attachment on those sampled
//! draws. It records the final early opaque city surface before late cull.
//! A still reserves the same untimed capture for a candidate convergence
//! frame. Only the frame read back into the resulting image is reported.
//! Tagged stills also compare this same depth attachment after CityPart::Rest,
//! before water and temporal resolve. Unchanged depth cannot establish final
//! color or exclude equal-depth replacements and non-depth-writing overlays.
//! Separate render passes can change tile traffic, hidden-surface rejection,
//! overlap and VT feedback. Their nested spans are never production timings.

use crate::{COUNTER_WORDS, DRAW_ARGS_BYTES, QUERIES_PER_FRAME, Renderer, scene::GpuObject};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::{Mutex, OnceLock};

mod attribution;
mod batch;
mod coverage;
mod demand;
mod geometry;
#[path = "city_probe/coverage/routes.rs"]
mod routes;
pub(crate) mod scalp;
pub(crate) mod instance_votes;
pub(crate) mod shaded;
pub(crate) mod split;
mod surface_delta;
#[cfg(test)]
pub(crate) use crate::virtual_texture::specialization as variant;
mod vt_prefix;
mod writer_cost;

// Up to seven class lists. The two outside endpoints remain city queries 2 and 3.
pub(super) const MAX_Q: u32 = QUERIES_PER_FRAME + 2 * (7 - 1);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Unsplit,
    Split,
    Timed,
    Cycle,
    Vt,
    VtNull,
    VtSplit,
    VtPartial,
    VtAbba,
    VtWriterCost,
    Coverage,
}

impl Mode {
    fn vt(self) -> bool {
        matches!(
            self,
            Self::Vt
                | Self::VtNull
                | Self::VtSplit
                | Self::VtPartial
                | Self::VtAbba
                | Self::VtWriterCost
        )
    }
}

fn setting() -> Option<Mode> {
    static SETTING: OnceLock<Option<Mode>> = OnceLock::new();
    *SETTING.get_or_init(|| match std::env::var("EO_LAB_CITY_PROBE").as_deref() {
        Ok("coverage") if copy_requested() => Some(Mode::Coverage),
        Ok("unsplit") => Some(Mode::Unsplit),
        Ok("split") => Some(Mode::Split),
        Ok("timed") => Some(Mode::Timed),
        Ok("cycle") => Some(Mode::Cycle),
        Ok("vt") => Some(Mode::Vt),
        Ok("vt-null") => Some(Mode::VtNull),
        Ok("vt-split") => Some(Mode::VtSplit),
        Ok("vt-partial") => Some(Mode::VtPartial),
        Ok("vt-abba") => Some(Mode::VtAbba),
        Ok("vt-writer-cost") => Some(Mode::VtWriterCost),
        _ => None,
    })
}

pub(super) fn vt_control() -> bool {
    matches!(
        setting(),
        Some(Mode::Vt | Mode::VtSplit | Mode::VtPartial | Mode::VtAbba)
    ) && crate::virtual_texture::enabled()
}

pub(super) fn vt_split() -> bool {
    matches!(
        setting(),
        Some(Mode::VtSplit | Mode::VtPartial | Mode::VtAbba | Mode::VtWriterCost)
    ) && crate::virtual_texture::enabled()
}

pub(super) fn coverage_enabled() -> bool {
    setting() == Some(Mode::Coverage)
}

pub(super) fn writer_cost() -> bool {
    setting() == Some(Mode::VtWriterCost)
}

pub(super) fn validate_batch() -> anyhow::Result<()> {
    batch::configured().map(|_| ()).map_err(anyhow::Error::msg)
}

pub(super) fn batch_study() -> bool {
    batch::active().is_some()
}

pub(super) fn vt_partial() -> bool {
    setting() == Some(Mode::VtPartial)
}

pub(super) fn vt_null() -> bool {
    setting() == Some(Mode::VtNull) && crate::virtual_texture::enabled()
}

pub(super) fn copies() -> bool {
    enabled() && copy_requested()
}

fn copy_requested() -> bool {
    static COPY: OnceLock<bool> = OnceLock::new();
    *COPY.get_or_init(|| std::env::var("EO_LAB_CITY_PROBE_COPY").as_deref() == Ok("1"))
}

pub(super) fn enabled() -> bool {
    setting().is_some()
}

pub(super) type Pending = Mutex<Option<Frame>>;

#[derive(PartialEq, Eq)]
struct Lane {
    name: &'static str,
    word: usize,
    offset: u64,
    bound: u32,
}

pub(super) struct Frame {
    id: u64,
    // Timed play frames own an exact query range. Stills never borrow one.
    set: Option<wgpu::QuerySet>,
    base: u32,
    mode: Mode,
    lanes: Vec<Lane>,
    snapshot: Option<Snapshot>,
    vt: Option<Comparison>,
    abba: Option<u8>,
    actual_writers: Vec<usize>,
    batch_masks: [u8; 3],
    scalp: Option<scalp::Record>,
    coverage: Option<coverage::Capture>,
    instance_votes: Option<instance_votes::Readback>,
    late_routes: Option<Result<routes::Late, &'static str>>,
}

struct Comparison {
    samples: vt_prefix::Samples,
    attribution: Option<attribution::Attribution>,
    writers: Vec<usize>,
    first_writers: Vec<usize>,
    lanes: Vec<Lane>,
    snapshot: Option<Snapshot>,
}

pub(super) fn arm(renderer: &Renderer, set: &wgpu::QuerySet, base: u32, id: u64) {
    if let (Some(pending), Some(mode)) = (&renderer.city_probe, setting()) {
        let mode = if mode == Mode::Cycle {
            [Mode::Unsplit, Mode::Split, Mode::Timed][(id / 32 % 3) as usize]
        } else {
            mode
        };
        *pending.lock().unwrap() = Some(Frame::new(id, Some(set.clone()), base, mode));
    }
}

pub(super) fn take(renderer: &Renderer, set: &wgpu::QuerySet, base: u32, id: u64) -> Option<Frame> {
    renderer
        .city_probe
        .as_ref()?
        .lock()
        .unwrap()
        .take()
        .filter(|f| f.id == id && f.set.as_ref() == Some(set) && f.base == base && !f.lanes.is_empty())
}

fn endpoints(i: u32, last: bool) -> [u32; 2] {
    let next = QUERIES_PER_FRAME + 2 * i;
    [
        if i == 0 { 2 } else { next - 1 },
        if last { 3 } else { next },
    ]
}

impl Frame {
    fn new(id: u64, set: Option<wgpu::QuerySet>, base: u32, mode: Mode) -> Self {
        Self {
            id,
            set,
            base,
            mode,
            lanes: Vec::with_capacity(7),
            snapshot: None,
            vt: None,
            abba: None,
            actual_writers: vec![],
            batch_masks: [0; 3],
            scalp: None,
            coverage: None,
            instance_votes: None,
            late_routes: None,
        }
    }

    pub(super) fn matches(&self, ts: Option<(&wgpu::QuerySet, u32)>) -> bool {
        self.lanes.is_empty() && match (&self.set, ts) {
            (Some(wanted), Some((set, start))) => wanted == set && self.base + 2 == start,
            (None, None) => self.mode == Mode::Coverage,
            _ => false,
        }
    }

    pub(super) fn count(&self) -> u32 {
        QUERIES_PER_FRAME
            + self.scalp.as_ref().map_or(0, scalp::Record::count)
            + if self.trial().is_some() {
                4
            } else if self.vt.is_some() {
                2
            } else if self.mode == Mode::Timed {
                2 * self.lanes.len().saturating_sub(1) as u32
            } else {
                0
            }
    }

    pub(super) fn split(&self) -> bool {
        matches!(self.mode, Mode::Split | Mode::Timed)
    }

    pub(super) fn split_mask(&self) -> Option<u8> {
        self.vt.as_ref()?;
        match self.mode {
            Mode::VtSplit => Some(split::mask(self.id)),
            Mode::VtWriterCost => Some(split::PARTIAL),
            Mode::VtPartial => Some(if self.isolated_original() {
                0
            } else {
                split::PARTIAL
            }),
            _ => None,
        }
    }

    fn trial(&self) -> Option<writer_cost::Trial> {
        self.vt.as_ref()?;
        (self.mode == Mode::VtWriterCost)
            .then(|| batch::trial(self.id))
            .flatten()
    }

    // Called only while encoding one of the two private redraws.
    pub(super) fn private_writer(&self, counter: u64) -> bool {
        let t = self.trial().expect("writer contrast was not armed");
        let arm = usize::from(!self.isolated_original());
        t.retained(arm, split::lane(counter / 4) as usize)
    }

    /// Record the selected pipeline, separate from nonempty geometry and
    /// actual per-page demand. A zero bound still needs the same pipeline.
    pub(super) fn street_batch(&mut self, private: bool, counter: u64) -> bool {
        let Some(study) = batch::active() else { return false };
        let arm = if private { usize::from(!self.isolated_original()) } else { 2 };
        if split::lane(counter / 4) != 2 || study.street_masks(self.id)[arm] != 4 {
            return false;
        }
        self.batch_masks[arm] |= 4;
        true
    }

    pub(super) fn record_production_writer(&mut self, counter: u64) {
        self.actual_writers.push((counter / 4) as usize);
    }

    pub(super) fn isolated_original(&self) -> bool {
        self.vt
            .as_ref()
            .and_then(|v| v.attribution.as_ref())
            .is_some_and(|v| v.first.is_none())
    }

    pub(super) fn private_group(&self, counter: u64) -> Option<&wgpu::BindGroup> {
        Some(self.vt.as_ref()?.attribution.as_ref()?.group(counter))
    }

    pub(super) fn arm_abba(&mut self, r: &Renderer) {
        if self.mode == Mode::VtAbba
            && !copies()
            && r.vt_control.is_some()
            && r.cc0.run_bits() != 0
            && r.cc0.active_vt().is_some_and(|v| v.ready())
        {
            self.abba = Some(split::abba(self.id));
        }
    }

    pub(super) fn draw_mask(&self, control: bool) -> Option<u8> {
        if control {
            self.split_mask()
        } else {
            self.abba
        }
    }

    pub(super) fn begin_coverage(&mut self, r: &Renderer, enc: &mut wgpu::CommandEncoder) {
        if self.mode == Mode::Coverage && self.wants_copy() {
            self.coverage = coverage::Capture::begin(r, enc, self.set.is_none());
        }
    }

    fn wants_copy(&self) -> bool {
        if self.mode == Mode::Coverage {
            return coverage_enabled() && (self.set.is_none() || coverage::sample(self.id));
        }
        if self.mode == Mode::VtWriterCost {
            return self.trial().is_some_and(|t| t.copy);
        }
        if matches!(self.mode, Mode::VtSplit | Mode::VtPartial) {
            copies() && self.vt.is_some() && self.id % 8 == 0
        } else {
            copies() && self.id % 32 == 16 && (!self.mode.vt() || self.vt.is_some())
        }
    }

    pub(super) fn start_control(&mut self, r: &Renderer, enc: &mut wgpu::CommandEncoder) -> bool {
        if self.mode == Mode::VtWriterCost {
            if !copies() || writer_cost::Trial::at(self.id).is_none() || r.vt_split.is_none() {
                return false;
            }
        }
        if matches!(self.mode, Mode::VtPartial | Mode::VtWriterCost) {
            if let Some(vt) = &self.vt {
                return vt.attribution.as_ref().is_some_and(|a| a.first.is_some())
                    && vt.lanes.is_empty();
            }
            if self.mode == Mode::VtPartial && (!copies() || self.id % 8 != 0) {
                return false;
            }
        }
        if !self.mode.vt() || self.mode == Mode::VtAbba || self.id % 2 != 0 || self.vt.is_some() {
            return false;
        }
        let Some(samples) = vt_prefix::Samples::begin(r, enc, self.mode) else {
            return false;
        };
        let attribution = if self.mode == Mode::VtWriterCost
            || (self.mode == Mode::VtPartial && self.id % 16 == 0)
        {
            let Some(proof) = attribution::Attribution::new(r, enc) else {
                return false;
            };
            Some(proof)
        } else {
            None
        };
        self.vt = Some(Comparison {
            samples,
            attribution,
            writers: vec![],
            first_writers: vec![],
            lanes: vec![],
            snapshot: None,
        });
        true
    }

    pub(super) fn control_timestamps(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        let q = self.base
            + QUERIES_PER_FRAME
            + if self.trial().is_some() && self.isolated_original() {
                2
            } else {
                0
            };
        wgpu::RenderPassTimestampWrites {
            query_set: self.set.as_ref().expect("control frames have timestamps"),
            beginning_of_pass_write_index: Some(q),
            end_of_pass_write_index: Some(q + 1),
        }
    }

    pub(super) fn timestamps(&self, last: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if self.mode == Mode::Split && !self.lanes.is_empty() && !last {
            return None;
        }
        let [a, b] = if self.mode == Mode::Timed {
            endpoints(self.lanes.len() as u32, last)
        } else {
            [2, 3]
        };
        Some(wgpu::RenderPassTimestampWrites {
            query_set: self.set.as_ref()?,
            beginning_of_pass_write_index: (self.mode == Mode::Timed || self.lanes.is_empty())
                .then_some(self.base + a),
            end_of_pass_write_index: (self.mode == Mode::Timed || last).then_some(self.base + b),
        })
    }

    pub(super) fn record(&mut self, counter: u64, offset: u64, bound: u32) {
        let word = (counter / 4) as usize;
        let name = match word {
            0 => "general",
            28 => "general_near",
            20 => "street",
            30 => "street_near",
            22 => "landmark",
            24 => "special",
            26 => "opaque_glass",
            _ => unreachable!("unexpected early opaque counter {word}"),
        };
        self.lanes.push(Lane {
            name,
            word,
            offset,
            bound,
        });
    }

    pub(super) fn record_writer(&mut self) {
        let word = self
            .lanes
            .last()
            .expect("feedback draw lacks a matching list")
            .word;
        if self.abba.is_some() {
            self.actual_writers.push(word);
            return;
        }
        self.vt
            .as_mut()
            .expect("feedback draw was not armed")
            .writers
            .push(word);
    }

    // The early render only reads these three buffers. Copy after the last
    // draw and before HZB/late cull, while they still name the same objects.
    pub(super) fn capture(
        &mut self,
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        colors: &[Option<wgpu::RenderPassColorAttachment<'_>>],
        control: bool,
    ) {
        if let Some(c) = &self.coverage {
            c.end(enc);
        }
        let take_snapshot = self.wants_copy();
        if control
            && let Some(vt) = self.vt.as_mut()
            && let Some(a) = vt.attribution.as_mut()
        {
            a.collect(enc);
            if a.first.is_none() {
                vt.first_writers = std::mem::take(&mut vt.writers);
                let copy = take_snapshot
                    .then(|| Snapshot::capture(r, enc, depth.texture(), colors, &self.lanes, false))
                    .flatten();
                a.first = Some((std::mem::take(&mut self.lanes), copy));
                return;
            }
        }
        if let Some(vt) = &self.vt {
            if control {
                vt.samples.end_probe(enc);
            } else {
                vt.samples.end_real(enc);
            }
        }
        if self.wants_copy() {
            let shot = self.set.is_none() && self.mode == Mode::Coverage;
            self.snapshot = Snapshot::capture(r, enc, depth.texture(), colors, &self.lanes, shot);
        }
        if control {
            let vt = self.vt.as_mut().expect("control was armed");
            vt.lanes = std::mem::take(&mut self.lanes);
            vt.snapshot = self.snapshot.take();
        }
    }

    fn describe_copy(&self) -> serde_json::Value {
        let mut data = self.snapshot.as_ref().map_or_else(
            || json!({"state":"unsupported"}),
            |s| s.describe(&self.lanes),
        );
        if self.mode == Mode::Coverage {
            data["submitted_kit_routes"] = routes::report(self.snapshot.as_ref(), &self.lanes, self.late_routes.as_ref(),
                self.coverage.as_ref().and_then(coverage::Capture::route_inputs));
            data["coverage"] = self.coverage.as_ref().map_or_else(
                || json!({"state":"unavailable"}),
                |c| c.report(self.snapshot.as_ref(), &data["geometry"]),
            );
        }
        data
    }

    pub(super) fn report(&self, ts: &[u64], period_ns: f64, drained_at: u64) {
        let [start, end] = [ts[2], ts[3]];
        let valid = ts[0] != 0
            && start >= ts[0]
            && end >= start
            && (end - ts[0]) as f64 * period_ns <= 1.0e10;
        let spans = self
            .lanes
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let span = (self.mode == Mode::Timed && valid)
                    .then(|| {
                        let [a, b] =
                            endpoints(i as u32, i + 1 == self.lanes.len()).map(|q| ts[q as usize]);
                        (a >= start && a <= b && b <= end).then(|| {
                            [
                                (a - start) as f64 * period_ns / 1e6,
                                (b - start) as f64 * period_ns / 1e6,
                            ]
                        })
                    })
                    .flatten();
                json!({"list":l.name, "word":l.word, "issued_slots":l.bound, "interval_ms":span})
            })
            .collect::<Vec<_>>();
        let wanted = self.wants_copy();
        let copy = wanted.then(|| self.describe_copy());
        let paired = self.vt.as_ref().map(|vt| {
            let a = ts[QUERIES_PER_FRAME as usize];
            let b = ts[QUERIES_PER_FRAME as usize + 1];
            let control_ms = (valid && a >= ts[0] && b > a && b <= end)
                .then(|| (b - a) as f64 * period_ns / 1e6);
            let other = vt.snapshot.as_ref().map(|s| s.describe(&vt.lanes));
            let match_copy =
                wanted.then(|| other.as_ref().is_some_and(|d| d["state"] == "ok") && other == copy);
            let differences = wanted
                .then(|| self.snapshot.as_ref()?.differences(vt.snapshot.as_ref()?))
                .flatten();
            let calibration=vt.attribution.as_ref().map(|a|{
                let first=a.first.as_ref();
                let c=first.and_then(|(lanes,s)|s.as_ref().map(|snapshot|snapshot.describe(lanes)));
                let exact=c.as_ref().is_some_and(|s|s["state"]=="ok") && c==copy;
                json!({"lists_match":first.is_some_and(|(l,_)|l==&self.lanes),"copy_match":exact,"failed_copy":if exact {None}else{c}})
            });
            let trial = self.trial();
            let timing = trial.map(|t| t.timing(ts,period_ns,valid));
            let gap_ms = control_ms.map(|_| (start as i128 - b as i128) as f64 * period_ns / 1e6);
            let mut result = json!({"extra_ms":control_ms,"gap_to_city_ms":gap_ms,"lists_match":vt.lanes==self.lanes,
                "split_mask":self.split_mask(),"writer_words":vt.writers,"calibration":calibration,"feedback":vt.samples.report(vt.attribution.as_ref(), trial),"copy_match":match_copy,"differences":differences,
                "extra_copy":if match_copy==Some(false){other}else{None}});
            if let Some(t) = timing {
                result["writer_cost"] = t;
                result["first_writer_words"] = json!(vt.first_writers);
                if wanted && result["calibration"]["copy_match"] != true {
                    let first = vt.attribution.as_ref().and_then(|a| a.first.as_ref()).and_then(|(_,s)| s.as_ref());
                    result["calibration"]["differences"] = json!(self.snapshot.as_ref().zip(first)
                        .and_then(|(actual, private)| actual.differences(private)));
                }
                if !wanted {
                    result["calibration"]["copy_match"] = serde_json::Value::Null;
                }
            }
            result
        });
        let complete = valid
            && end > start
            && paired.as_ref().is_none_or(|v| v["extra_ms"].is_number())
            && (self.trial().is_none()
                || paired.as_ref().is_some_and(|v| {
                    v["writer_cost"]["reference_ms"].is_number()
                        && v["writer_cost"]["contrast_ms"].is_number()
                }))
            && (self.mode != Mode::Timed || spans.iter().all(|l| !l["interval_ms"].is_null()));
        eprintln!(
            "[CITY_PROBE] {}",
            json!({
                "frame":self.id, "mode":format!("{:?}", self.mode), "last_begin_before_poll":drained_at,
                "early_ms":valid.then(|| (end-start) as f64 * period_ns / 1e6),
                "timing_complete":complete, "queries":self.count(), "vt_control":paired,
                "abba_mask":self.abba,"actual_writer_words":self.actual_writers,"lists":spans, "copy_requested":wanted, "copy":copy,
                "batch_pipeline_masks":batch::active().map(|_| self.batch_masks),
                "resolved_scalp":self.scalp.as_ref().map(|s| s.report(ts,period_ns)),
            })
        );
    }
}

/// Untimed copy of one candidate still. Consume only after its image
/// read has drained the mapped buffers. Dropping other candidates is cheap.
pub struct ShotCoverage(Option<Frame>);

impl ShotCoverage {
    pub fn report(self) -> serde_json::Value {
        let Some(frame) = self.0 else {
            return json!({"state":"unavailable"});
        };
        // A regional view can have real instance shading without an early
        // city pass. Keep the original early coverage verdict independent.
        let mut report = if frame.lanes.is_empty() {
            json!({"state":"unavailable", "shot_frame":frame.id})
        } else {
            json!({
                "scope": "shot_early_opaque",
                "shot_frame": frame.id,
                "copy": frame.describe_copy(),
            })
        };
        if instance_votes::enabled() {
            report["instance_vt"] = frame.instance_votes.as_ref().map_or_else(
                || json!({"state":"unavailable"}),
                instance_votes::Readback::report,
            );
        }
        report
    }
}

impl Renderer {
    /// Record the normal draw once, in the absence of a live timing slot.
    /// The renderer is driven by a single owner throughout the draw.
    pub fn sample_shot_city(&self, shot_frame: u64, draw: impl FnOnce()) -> ShotCoverage {
        let slot = self.city_probe.as_ref().filter(|_| coverage_enabled()).filter(|pending| {
            let mut slot = pending.lock().unwrap();
            if slot.is_some() {
                return false;
            }
            *slot = Some(Frame::new(shot_frame, None, 0, Mode::Coverage));
            true
        });
        draw();
        let captured = slot.and_then(|pending| {
            pending.lock().unwrap().take_if(|f| f.set.is_none() && f.id == shot_frame)
        });
        ShotCoverage(captured.filter(|f| !f.lanes.is_empty() || instance_votes::enabled()))
    }
}

/// Only the real late opaque draw paired with a coverage-mode early copy.
pub(super) fn late_routes_requested(r: &Renderer) -> bool {
    r.city_probe.as_ref().is_some_and(|pending| {
        pending.lock().unwrap().as_ref().is_some_and(|f| {
            f.mode == Mode::Coverage && f.snapshot.is_some() && f.late_routes.is_none()
        })
    })
}

pub(super) fn capture_late_routes(
    r: &Renderer, enc: &mut wgpu::CommandEncoder, lanes: Vec<(u64, u64, u32)>,
) {
    let Some(pending) = &r.city_probe else { return };
    let mut guard = pending.lock().unwrap();
    let Some(f) = guard.as_mut().filter(|f| f.mode == Mode::Coverage && f.late_routes.is_none()) else { return };
    let Some(snapshot) = f.snapshot.as_ref() else { return };
    if snapshot.objects != r.object_count {
        f.late_routes = Some(Err("late_object_table_changed"));
        return;
    }
    if f.coverage.as_ref().is_some_and(|c| !c.routes_current(r)) {
        f.late_routes = Some(Err("late_bank_roster_changed"));
        return;
    }
    // Keep the combined upper bound used by the early coverage capture.
    // A large snapshot may leave no room; its existing evidence still maps.
    let reserved = coverage::extra_bytes()
        + if f.set.is_none() && instance_votes::enabled() { instance_votes::BYTES } else { 0 };
    let budget = r.look.device.limits().max_buffer_size.min(128 * 1024 * 1024)
        .saturating_sub(reserved).saturating_sub(snapshot.buf.size());
    f.late_routes = Some(routes::Late::capture(r, enc, &f.lanes, lanes, budget));
}

/// Candidate shot or scheduled coverage sample, independent of face-key output.
pub(super) fn grass_requested(r: &Renderer) -> bool {
    r.city_probe.as_ref().is_some_and(|pending| {
        coverage_enabled() && pending.lock().unwrap().as_ref()
            .is_some_and(|f| f.mode == Mode::Coverage && f.wants_copy())
    })
}

pub(super) fn shot_depth_requested(r: &Renderer) -> bool {
    r.city_shaded.is_some() && r.city_probe.as_ref().is_some_and(|pending| {
        pending.lock().unwrap().as_ref().is_some_and(|f| {
            f.set.is_none() && f.mode == Mode::Coverage
        })
    })
}

pub(super) fn finish_shot_depth(
    r: &Renderer,
    enc: &mut wgpu::CommandEncoder,
    depth: &wgpu::TextureView,
    complete: bool,
) {
    let Some(pending) = &r.city_probe else { return };
    let mut guard = pending.lock().unwrap();
    let Some(snapshot) = guard.as_mut().and_then(|f| f.snapshot.as_mut()) else { return };
    let Some(source) = snapshot.pending_depth.take() else { return };
    // The early copy validated format, extent, sample count and row alignment.
    // Never compare a replacement texture or a history/upsampled depth.
    if complete && &source == depth.texture() && source.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        let offset = snapshot.buf.size() - SHOT_DEPTH_BYTES;
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &snapshot.buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(source.width() * 4),
                    rows_per_image: Some(source.height()),
                },
            },
            source.size(),
        );
        snapshot.post_rest = Some(offset as usize..snapshot.buf.size() as usize);
    }
    snapshot.map(enc);
}

const SHOT_DEPTH_BYTES: u64 = 1920 * 1080 * 4;

struct Snapshot {
    buf: wgpu::Buffer,
    objects: u32,
    geometry_bytes: usize,
    // Depth first, then HDR and G-buffer in actual attachment order.
    surfaces: Vec<std::ops::Range<usize>>,
    formats: Vec<(&'static str, wgpu::TextureFormat)>,
    sample_size: [u32; 2],
    sample_pixels: Vec<[u32; 2]>,
    omitted_gbuffer_targets: usize,
    // Keep the post-Rest copy out of the ordered early attachment hashes.
    pending_depth: Option<wgpu::Texture>,
    post_rest: Option<std::ops::Range<usize>>,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

fn attachment_texel<'a>(data: &'a [u8], range: &std::ops::Range<usize>, size: [u32; 2],
                         pixel: [u32; 2], bpp: usize) -> Option<&'a [u8]> {
    if bpp == 0 || pixel[0] >= size[0] || pixel[1] >= size[1] {
        return None;
    }
    // The snapshot capture accepts only tightly packed, row-aligned
    // attachments. Its stored ranges exactly describe their byte spans.
    let i = (pixel[1] as usize).checked_mul(size[0] as usize)?.checked_add(pixel[0] as usize)?;
    let at = range.start.checked_add(i.checked_mul(bpp)?)?;
    let end = at.checked_add(bpp)?;
    if end > range.end { return None; }
    data.get(at..end)
}

impl Snapshot {
    fn capture(
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::Texture,
        colors: &[Option<wgpu::RenderPassColorAttachment<'_>>],
        lanes: &[Lane],
        shot: bool,
    ) -> Option<Self> {
        if r.object_count == 0 || depth.format() != crate::DEPTH_FORMAT {
            return None;
        }
        let counters = (COUNTER_WORDS * 4) as u64;
        let objects = u64::from(r.object_count) * size_of::<GpuObject>() as u64;
        if counters > r.counter_buf.size() || objects > r.object_buf.size() {
            return None;
        }
        let mut geometry = counters + objects;
        for lane in lanes {
            let bytes = u64::from(lane.bound) * DRAW_ARGS_BYTES;
            if lane.offset.checked_add(bytes)? > r.draw_buf.size() {
                return None;
            }
            geometry = geometry.checked_add(bytes)?;
        }
        let mut total = geometry.next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
        let mut targets = Vec::new();
        for tex in std::iter::once(depth).chain(colors.iter().flatten().map(|c| c.view.texture())) {
            let size = tex.size();
            if !tex.usage().contains(wgpu::TextureUsages::COPY_SRC)
                || tex.sample_count() != 1
                || (size.width, size.height, size.depth_or_array_layers) != (1920, 1080, 1)
            {
                return None;
            }
            let aspect = if tex.format() == crate::DEPTH_FORMAT {
                wgpu::TextureAspect::DepthOnly
            } else {
                wgpu::TextureAspect::All
            };
            let row = size.width * tex.format().block_copy_size(Some(aspect))?;
            if row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT != 0 {
                return None;
            }
            let start = total;
            total = total.checked_add(u64::from(row) * u64::from(size.height))?;
            targets.push((tex, aspect, row, start..total));
        }
        // The optional pixel and feedback copy shares the snapshot budget.
        let reserved = if coverage_enabled() {
            coverage::extra_bytes() + if shot && instance_votes::enabled() { instance_votes::BYTES } else { 0 }
        } else {
            0
        };
        let limit = r.look.device.limits().max_buffer_size.min(128 * 1024 * 1024)
            .checked_sub(reserved)?;
        let tagged = r.city_shaded.as_ref().is_some_and(|p| {
            targets.last().is_some_and(|(texture, ..)| p.owns(texture))
        });
        // Reserve a second D32 in the same mapped buffer only for a tagged
        // still. If commands + D32 + HDR + keys barely fit, keep early proof.
        let reserve_depth = shot && tagged
            && targets.get(1)?.3.end + shaded::BYTES + SHOT_DEPTH_BYTES <= limit;
        let extra = if reserve_depth { SHOT_DEPTH_BYTES } else { 0 };
        let limit = limit.checked_sub(extra)?;
        let mut omitted_gbuffer_targets = 0;
        if total > limit {
            if !tagged {
                return None;
            }
            let mut keys = targets.pop()?;
            (total, omitted_gbuffer_targets) = shaded::fit_snapshot(
                total, limit,
                targets.get(2..)?.iter().rev().map(|(_, _, _, range)| range.end - range.start),
            )?;
            targets.truncate(targets.len() - omitted_gbuffer_targets);
            keys.3 = targets.last()?.3.end..total;
            targets.push(keys);
        }
        let buf = r.look.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("city-probe-snapshot"),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            size: total + extra,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&r.counter_buf, 0, &buf, 0, counters);
        enc.copy_buffer_to_buffer(&r.object_buf, 0, &buf, counters, objects);
        let mut pos = counters + objects;
        for l in lanes {
            let bytes = u64::from(l.bound) * DRAW_ARGS_BYTES;
            if bytes > 0 {
                enc.copy_buffer_to_buffer(&r.draw_buf, l.offset, &buf, pos, bytes);
            }
            pos += bytes;
        }
        let mut surfaces = Vec::new();
        let mut formats = Vec::new();
        for (texture, aspect, row, range) in targets {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: range.start,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(texture.height()),
                    },
                },
                texture.size(),
            );
            let name = match surfaces.len() {
                0 => "depth",
                1 => "HDR",
                _ if tagged && texture.format() == shaded::FORMAT => shaded::NAME,
                _ => {
                    use crate::rt_composite::GSlot::*;
                    [(A, "A"), (B, "B"), (N, "N"), (C, "C"), (D, "D"), (K, "K")]
                        .into_iter()
                        .find(|(slot, _)| {
                            r.rt_composite
                                .as_ref()
                                .and_then(|c| c.view(*slot))
                                .is_some_and(|v| v.texture() == texture)
                        })
                        .map_or("unidentified", |(_, name)| name)
                }
            };
            formats.push((name, texture.format()));
            surfaces.push(range.start as usize..range.end as usize);
        }
        let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let snapshot = Self {
            buf,
            objects: r.object_count,
            geometry_bytes: geometry as usize,
            surfaces,
            formats,
            sample_size: [depth.width(), depth.height()],
            sample_pixels: r.light_samples.get().map_or_else(Vec::new, |m| m.wall_pixels([depth.width(), depth.height()])),
            omitted_gbuffer_targets,
            pending_depth: reserve_depth.then(|| depth.clone()),
            post_rest: None,
            state,
        };
        if !reserve_depth {
            snapshot.map(enc);
        }
        Some(snapshot)
    }

    fn map(&self, enc: &mut wgpu::CommandEncoder) {
        let status = self.state.clone();
        enc.map_buffer_on_submit(&self.buf, wgpu::MapMode::Read, .., move |r| {
            status.store(
                if r.is_ok() { 1 } else { 2 },
                std::sync::atomic::Ordering::Release,
            );
        });
    }

    // Numeric diagnostics never change the exact draw or digest gate.
    fn differences(&self, control: &Self) -> Option<Vec<serde_json::Value>> {
        use std::sync::atomic::Ordering;
        if self.state.load(Ordering::Acquire) != 1
            || control.state.load(Ordering::Acquire) != 1
            || self.formats != control.formats
            || self.surfaces != control.surfaces
        {
            return None;
        }
        let reference = self.buf.slice(..).get_mapped_range().ok()?;
        let extra = control.buf.slice(..).get_mapped_range().ok()?;
        self.formats
            .iter()
            .zip(&self.surfaces)
            .map(|(&(name, format), range)| {
                let stats = surface_delta::compare(
                    format,
                    1920,
                    &reference[range.clone()],
                    &extra[range.clone()],
                )?;
                Some(json!({"name":name,"format":format!("{format:?}"),"stats":stats}))
            })
            .collect()
    }

    // The live timer already defers its own readback. Do not wait on a probe.
    // These values are extracted from the already completed exact early
    // attachment and post-Rest depth snapshot. No additional GPU copy.
    fn lighting_taps(&self, data: &[u8], tagged: bool) -> serde_json::Value {
        let rows: Vec<_> = self.sample_pixels.iter().map(|&pixel| {
            let word = |range: &std::ops::Range<usize>| {
                attachment_texel(data, range, self.sample_size, pixel, 4)
                    .and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
            };
            let early = self.surfaces.first().and_then(word);
            let late = self.post_rest.as_ref().and_then(word);
            let depth = |bits: Option<u32>| bits.map(f32::from_bits).filter(|x| x.is_finite());
            let key = if tagged { self.surfaces.last().and_then(word) } else { None };
            let mut colors = serde_json::json!({});
            for ((name, f), range) in self.formats.iter().zip(&self.surfaces).skip(1) {
                if let Some(bpp) = crate::light_samples::bytes_per_pixel(*f) {
                    if let Some(b) = attachment_texel(data, range, self.sample_size, pixel, bpp) {
                        let rgba = crate::light_samples::decode(*f, b);
                        if rgba.iter().all(|x| x.is_finite()) {
                            colors[*name] = serde_json::json!(rgba);
                        }
                    }
                }
            }
            serde_json::json!({
                "pixel":pixel,"early_depth_bits":early,"early_depth":depth(early),
                "post_rest_depth_bits":late,"post_rest_depth":depth(late),
                "same_depth_bits":early.zip(late).map(|(a,b)| a==b),
                "early_face_key":key,"early_colors":colors,
            })
        }).collect();
        serde_json::json!({
            "size":self.sample_size,"rows":rows,
            "scope":"Early attachment texels and post-Rest depth from exact saved copies. Equal depth alone does not prove unchanged ownership. A zero face key identifies ordinary early geometry."
        })
    }

    fn describe(&self, lanes: &[Lane]) -> serde_json::Value {
        match self.state.load(std::sync::atomic::Ordering::Acquire) {
            0 => return json!({"state":"pending_at_poll"}),
            1 => {}
            _ => return json!({"state":"map_failed"}),
        }
        let Ok(view) = self.buf.slice(..).get_mapped_range() else {
            return json!({"state":"range_failed"});
        };
        let mut hashes = self
            .surfaces
            .iter()
            .map(|range| {
                Sha256::digest(&view[range.clone()])
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            })
            .collect::<Vec<_>>();
        let geometry = geometry::describe(lanes, self.objects, &view[..self.geometry_bytes]);
        let tagged = self.formats.last() == Some(&(shaded::NAME, shaded::FORMAT));
        let key_digest = tagged.then(|| hashes.pop().unwrap());
        let mut result = json!({"state":if geometry.is_some() {"ok"} else {"geometry_failed"},
                "bytes":view.len(), "depth_sha256":hashes[0],"color_sha256":hashes[1..],"geometry":geometry});
        if let Some(range) = &self.post_rest {
            let digest = Sha256::digest(&view[range.clone()])
                .iter().map(|b| format!("{b:02x}")).collect::<String>();
            result["post_rest_depth_sha256"] = json!(digest);
        }
        if !self.sample_pixels.is_empty() {
            result["lighting_taps"] = self.lighting_taps(&view, tagged);
        }
        if shaded::requested() {
            result["early_face_keys"] = json!({
                "captured":tagged, "sha256":key_digest,
                "attachment_bytes": tagged.then_some(shaded::BYTES),
                "omitted_gbuffer_copies":self.omitted_gbuffer_targets,
                "color_targets":self.formats.iter().skip(1).take(hashes.len()-1)
                    .map(|(name, _)| name).collect::<Vec<_>>(),
            });
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copied_attachment_texel_uses_exact_row_and_bounds() {
        let data: Vec<u8> = (0..40).collect();
        let range=4..28;
        assert_eq!(attachment_texel(&data,&range,[3,2],[2,1],4),Some(&data[24..28]));
        assert!(attachment_texel(&data,&range,[3,2],[3,0],4).is_none());
        assert!(attachment_texel(&data,&(4..27),[3,2],[2,1],4).is_none());
        assert!(attachment_texel(&data,&range,[3,2],[0,2],4).is_none());
    }

    #[test]
    fn shot_accepts_one_untimed_pass_and_preserves_its_ordinal() {
        let mut shot = Frame::new(72, None, 0, Mode::Coverage);
        assert!(shot.matches(None));
        shot.record(0, 0, 1);
        assert!(!shot.matches(None));
        assert!(shot.timestamps(true).is_none());
        let result = ShotCoverage(Some(shot)).report();
        assert_eq!(result["shot_frame"], 72);
        assert_eq!(result["copy"]["state"], "unsupported");
        assert_eq!(result["copy"]["coverage"]["state"], "unavailable");
        assert!(!Frame::new(72, None, 0, Mode::Timed).matches(None));
        assert_eq!(ShotCoverage(None).report()["state"], "unavailable");
    }

    #[test]
    fn nested_ranges_cover_only_live_queries_once() {
        for count in 3..=7 {
            let mut queries = (0..count)
                .flat_map(|i| endpoints(i, i + 1 == count))
                .collect::<Vec<_>>();
            assert_eq!(queries.remove(0), 2);
            assert_eq!(queries.pop(), Some(3));
            assert_eq!(
                queries,
                (QUERIES_PER_FRAME..QUERIES_PER_FRAME + 2 * (count - 1)).collect::<Vec<_>>()
            );
            assert!(queries.iter().all(|&q| q < MAX_Q));
        }
    }
}
