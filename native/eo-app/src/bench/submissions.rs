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
    #[serde(skip)]
    start_s: f64,
    #[serde(skip)]
    end_s: f64,
    longest_gap_ms: f64,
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
    // The full union sorted the intervals by start. A nested command
    // buffer can end earlier than another buffer still running.
    let mut last = intervals[0].1;
    let mut longest_gap_s = 0.0_f64;
    for &(start, end) in &intervals[1..] {
        longest_gap_s = longest_gap_s.max(start - last);
        last = last.max(end);
    }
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
        start_s: intervals[0].0,
        end_s: last,
        longest_gap_ms: longest_gap_s * 1000.0,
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
        // Use the adjacent frame even if it was warmup. A missing capture
        // breaks the chain. Negative offsets mean the spans overlap.
        let previous = frame.checked_sub(1).and_then(|i| frames.get(i)).and_then(Option::as_ref);
        row["start_after_previous_end_ms"] = json!(previous.map(|p| (t.start_s - p.end_s) * 1000.0));
        row["uncovered_in_span_ms"] = json!((t.span_ms - t.union_ms).max(0.0));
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
        "gap_definition": "Gaps measure time outside captured command buffers. Other queues can run during a gap, and buffers can contain waits.",
        "complete": complete, "earlier_ms":summary(&earlier), "union_ms":summary(&covered),
        "span_ms":summary(&spans), "frame_total_ms":summary(&totals), "frames": rows
    });
    (data, worst)
}

// Hitch rows are sorted by cost. Join by the original frame number, not
// their position in that ranking. Pass end increments include intervening
// work and gaps, but avoid double counting overlapping pass windows.
pub(super) fn attach_hitches(hitches: &mut [Value], rows: &[Value], warmup: usize, serial: &[Vec<f64>]) {
    for hitch in hitches {
        let Some(k) = hitch["frame"].as_u64().and_then(|frame| (frame as usize).checked_sub(warmup)) else {
            continue;
        };
        let Some(row) = rows.get(k).filter(|row| row["frame"] == hitch["frame"]) else {
            continue;
        };
        hitch["metal_submissions"] = row.clone();
        if row["cull_to_post_ms"].is_number() {
            let increments = super::SERIAL.iter().zip(serial)
                .map(|(&(name, _), values)| (name.to_owned(), json!(values[k])))
                .collect();
            hitch["gpu_serial_ms"] = Value::Object(increments);
        }
    }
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
    fn the_longest_gap_excludes_nested_and_overlapping_buffers() {
        let t = measure(([1, 1, 3], vec![
            (1.000, 1.004), (1.001, 1.002), (1.003, 1.008), (1.010, 1.011), (1.012, 1.013),
        ])).unwrap();
        assert!((t.union_ms - 10.0).abs() < 1e-9);
        assert!((t.longest_gap_ms - 2.0).abs() < 1e-9);
        let (data, worst) = report(&[Some(t)], 0, &[1.0], &[4.0]);
        let row = &data["frames"][0];
        assert!((row["uncovered_in_span_ms"].as_f64().unwrap() - 3.0).abs() < 1e-9);
        assert!((row["longest_gap_ms"].as_f64().unwrap() - 2.0).abs() < 1e-9);
        assert!((worst.unwrap() - 11.0).abs() < 1e-9);
    }

    #[test]
    fn hitches_join_by_frame_across_warmup_missing_and_overlapping_captures() {
        let single = |a, b| measure(([0, 0, 1], vec![(a, b)]));
        let frames = [
            single(1.000, 1.001),
            single(1.003, 1.004),
            None,
            single(1.005, 1.009),
            single(1.008, 1.011),
        ];
        let (data, worst) = report(&frames, 1, &[1.0; 4], &[2.0, 3.0, 4.0, 5.0]);
        assert!(worst.is_none());
        let mut hitches = [json!({"frame":4}), json!({"frame":2}), json!({"frame":1}), json!({"frame":3})];
        let serial = vec![vec![2.0, 3.0, 4.0, 5.0]; super::super::SERIAL.len()];
        attach_hitches(&mut hitches, data["frames"].as_array().unwrap(), 1, &serial);
        assert_eq!(hitches[0]["gpu_serial_ms"]["cull"], 5.0);
        assert_eq!(hitches[1]["metal_submissions"]["missing"], true);
        assert_eq!(hitches[1]["gpu_serial_ms"]["cull"], 3.0);
        let offset = |i: usize| hitches[i]["metal_submissions"]["start_after_previous_end_ms"].as_f64();
        assert!((offset(0).unwrap() + 1.0).abs() < 1e-9);
        assert!((offset(2).unwrap() - 2.0).abs() < 1e-9);
        assert!(offset(3).is_none());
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
