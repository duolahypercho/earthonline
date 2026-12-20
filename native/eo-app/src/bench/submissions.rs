//! Optional Metal command-buffer timings. Capture all submissions on the
//! render thread, including uploads and posed BLAS builds before the main
//! submit. Retire handles at the benchmark's existing fences.
use super::summary;
#[cfg(target_os = "macos")]
use eo_render::pace::frame_timing::{Capture, Submitted};
use serde_json::{Value, json};

#[derive(Debug, serde::Serialize)]
struct Times {
    boundary: &'static str,
    pre_encoder_buffers: usize,
    encode_aux_buffers: usize,
    main_submit_buffers: usize,
    post_submit_buffers: usize,
    pre_encoder_ms: f64,
    encode_aux_ms: f64,
    main_submit_ms: f64,
    post_submit_ms: f64,
    buffers: usize,
    earlier_buffers: usize,
    earlier_ms: f64,
    union_ms: f64,
    span_ms: f64,
}

// GPU command buffers can overlap on Metal. Count each covered interval
// once and keep the enclosing duration (including idle gaps) separately.
fn covered_ms(intervals: &mut [(f64, f64)]) -> f64 {
    intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut end = 0.0_f64;
    let mut total = 0.0;
    for &(a, b) in intervals.iter() {
        total += (b - a.max(end)).max(0.0);
        end = end.max(b);
    }
    total * 1000.0
}

fn measure(([encoder, split, end], mut intervals): ([usize; 3], Vec<(f64, f64)>)) -> Option<Times> {
    if encoder > split
        || split >= end
        || end > intervals.len()
        || intervals
            .iter()
            .any(|&(a, b)| !a.is_finite() || !b.is_finite() || a <= 0.0 || b < a)
    {
        return None;
    }
    // Compute the smallest groups first. covered_ms sorts its slice, so
    // computing the prefix or full union first would mix submissions.
    let pre_encoder_ms = covered_ms(&mut intervals[..encoder]);
    let encode_aux_ms = covered_ms(&mut intervals[encoder..split]);
    let main_submit_ms = covered_ms(&mut intervals[split..end]);
    let post_submit_ms = covered_ms(&mut intervals[end..]);
    let earlier_ms = covered_ms(&mut intervals[..split]);
    let union_ms = covered_ms(&mut intervals);
    let last = intervals.iter().map(|&(_, b)| b).fold(0.0_f64, f64::max);
    let span_ms = (last - intervals[0].0) * 1000.0;
    (union_ms > 0.0 && main_submit_ms > 0.0).then_some(Times {
        boundary: "explicit-main-submit-v1",
        pre_encoder_buffers: encoder,
        encode_aux_buffers: split - encoder,
        main_submit_buffers: end - split,
        post_submit_buffers: intervals.len() - end,
        pre_encoder_ms,
        encode_aux_ms,
        main_submit_ms,
        post_submit_ms,
        buffers: intervals.len(),
        earlier_buffers: split,
        earlier_ms,
        union_ms,
        span_ms,
    })
}

#[cfg(target_os = "macos")]
#[derive(Default)]
pub(super) struct Recorder {
    pending: std::collections::VecDeque<Submitted>,
    frames: Vec<Option<Times>>,
}

#[cfg(target_os = "macos")]
impl Recorder {
    pub fn submit(&mut self, capture: Capture) {
        self.pending.push_back(capture.finish());
    }

    pub fn poll(&mut self) {
        // Allow independent queues to finish asynchronously. A lag beyond
        // eight in-flight frames invalidates the measurement instead of
        // retaining a segment's worth of Metal command buffers.
        while self.pending.len() > 8 || self.pending.front().is_some_and(Submitted::ready) {
            self.retire();
        }
    }

    fn retire(&mut self) {
        if let Some(submitted) = self.pending.pop_front() {
            self.frames.push(submitted.times().and_then(measure));
        }
    }

    pub fn finish(mut self, warmup: usize, cpu: &[f64], gpu: &[f64]) -> (Value, Option<f64>) {
        while !self.pending.is_empty() {
            self.retire();
        }
        report(&self.frames, warmup, cpu, gpu)
    }
}

fn report(
    frames: &[Option<Times>],
    warmup: usize,
    cpu: &[f64],
    gpu: &[f64],
) -> (Value, Option<f64>) {
    let mut totals = Vec::new();
    let mut covered = Vec::new();
    let mut spans = Vec::new();
    let mut earlier = Vec::new();
    let mut rows = Vec::new();
    for (k, &cpu_ms) in cpu.iter().enumerate() {
        let frame = k + warmup;
        let pass_ms = gpu.get(k).copied().filter(|g| g.is_finite() && *g > 0.0);
        let Some(t) = frames.get(frame).and_then(Option::as_ref) else {
            rows.push(
                json!({"frame":frame,"cpu_ms":cpu_ms,"cull_to_post_ms":pass_ms,"missing":true}),
            );
            continue;
        };
        let total = pass_ms
            .filter(|_| cpu_ms.is_finite() && cpu_ms >= 0.0)
            .map(|g| cpu_ms + g.max(t.union_ms));
        if let Some(value) = total.filter(|v| v.is_finite()) {
            totals.push(value);
        }
        covered.push(t.union_ms);
        spans.push(t.span_ms);
        earlier.push(t.earlier_ms);
        let mut row = json!(t);
        row["frame"] = json!(frame);
        row["cpu_ms"] = json!(cpu_ms);
        row["cull_to_post_ms"] = json!(pass_ms);
        row["frame_total_ms"] = json!(total);
        rows.push(row);
    }
    let complete = !totals.is_empty()
        && totals.len() == cpu.len()
        && frames.len() == warmup + cpu.len()
        && gpu.len() == cpu.len();
    let worst = complete.then(|| totals.iter().copied().fold(0.0_f64, f64::max));
    let data = json!({
        "scope": "Render-thread Metal command buffers. The union includes all four groups, which may overlap. Span includes gaps.",
        "frame_total_definition": "Conservative serial cost: CPU including pump + max(cull to post, union of Metal command buffer intervals)",
        "complete": complete, "earlier_ms":summary(&earlier), "union_ms":summary(&covered),
        "span_ms":summary(&spans), "frame_total_ms":summary(&totals), "frames": rows
    });
    (data, worst)
}

#[cfg(target_os = "macos")]
pub(crate) mod play;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlaps_and_gaps_are_not_charged_twice() {
        let t = measure((
            [1, 2, 4],
            vec![
                (1.003, 1.004),
                (1.001, 1.005),
                (1.004, 1.007),
                (1.009, 1.010),
            ],
        ))
        .unwrap();
        assert!((t.earlier_ms - 4.0).abs() < 1e-9);
        assert!((t.union_ms - 7.0).abs() < 1e-9);
        assert!((t.span_ms - 9.0).abs() < 1e-9);
    }

    #[test]
    fn a_later_signal_does_not_move_the_main_submit() {
        let commands = vec![
            (1.003, 1.005),
            (1.001, 1.004),
            (1.004, 1.006),
            (1.005, 1.014),
            (1.015, 1.015),
        ];
        let t = measure(([1, 2, 4], commands.clone())).unwrap();
        assert_eq!(t.main_submit_buffers, 2);
        assert_eq!(t.post_submit_buffers, 1);
        assert!((t.pre_encoder_ms - 2.).abs() < 1e-9);
        assert!((t.encode_aux_ms - 3.).abs() < 1e-9);
        assert!((t.earlier_ms - 4.).abs() < 1e-9);
        assert!((t.main_submit_ms - 10.).abs() < 1e-9);
        assert_eq!(t.post_submit_ms, 0.);
        assert!((t.union_ms - 13.).abs() < 1e-9);
        for bad in [[2, 1, 4], [1, 2, 2], [1, 2, 6], [1, 4, 5]] {
            assert!(measure((bad, commands.clone())).is_none());
        }
    }

    #[test]
    fn warmup_excluded_and_same_frame_spike_kept() {
        let frames = [
            None,
            measure(([1, 1, 2], vec![(1.0, 1.003), (1.003, 1.009)])),
            measure(([0, 0, 1], vec![(2.0, 2.003)])),
        ];
        let (data, worst) = report(&frames, 1, &[1.5, 3.0], &[6.0, 5.0]);
        assert!((worst.unwrap() - 10.5).abs() < 1e-9);
        assert_eq!(data["frames"][1]["frame_total_ms"], 8.0);
        assert_eq!(data["frames"][0]["frame"], 1);
        assert_eq!(data["frames"][0]["boundary"], "explicit-main-submit-v1");
    }

    #[test]
    fn partial_timings_cannot_certify_a_path() {
        assert!(measure(([0, 0, 0], vec![])).is_none());
        assert!(measure(([0, 0, 1], vec![(1., f64::NAN)])).is_none());
        assert!(measure(([1, 1, 2], vec![(1., 1.2), (1.4, 1.3)])).is_none());
        let frames = [measure(([0, 0, 1], vec![(1., 1.001)])), None];
        assert!(report(&frames, 0, &[2., 2.], &[3., 3.]).1.is_none());
        assert!(report(&frames[..1], 0, &[-1.], &[2.]).1.is_none());
        assert!(report(&frames[..1], 0, &[2.], &[]).1.is_none());
        assert!(report(&frames[..1], 0, &[2.], &[f64::NAN]).1.is_none());
    }
}
