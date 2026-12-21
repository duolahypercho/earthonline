//! Optional direct timing of the existing post-resolve coverage pass.
//! These endpoints occupy spare diagnostic slots after all city queries.
//! An absent draw is reported explicitly and does not reserve a query.
use super::{MAX_Q, Mode, Renderer};
use serde_json::{Value, json};
use std::sync::OnceLock;

fn requested() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("EO_LAB_SCALP_TIMES").as_deref() == Ok("1"))
}

#[derive(Default)]
pub(crate) struct Record {
    offset: Option<u32>,
    draws: Vec<Draw>,
}

struct Draw {
    slot: u32,
    job: u32,
    curves: u32,
    ordered: bool,
    vertices: u32,
    instances: u32,
}

impl Record {
    pub(crate) fn issued(
        &mut self,
        slot: u32,
        job: u32,
        curves: u32,
        ordered: bool,
        vertices: u32,
        instances: u32,
    ) {
        self.draws.push(Draw {
            slot,
            job,
            curves,
            ordered,
            vertices,
            instances,
        });
    }

    pub(super) fn count(&self) -> u32 {
        if self.offset.is_some() { 2 } else { 0 }
    }

    pub(super) fn report(&self, ts: &[u64], period_ns: f64) -> Value {
        let Some(q) = self.offset else {
            return json!({"status":"absent","draws":[]});
        };
        let timing = (|| {
            let anchor = *ts.first()?;
            let start = *ts.get(q as usize)?;
            let end = *ts.get(q as usize + 1)?;
            (anchor > 0
                && start >= anchor
                && end > start
                && period_ns > 0.
                && (end - anchor) as f64 * period_ns <= 1.0e10)
                .then(|| {
                    [
                        (start - anchor) as f64 * period_ns / 1e6,
                        (end - anchor) as f64 * period_ns / 1e6,
                        (end - start) as f64 * period_ns / 1e6,
                    ]
                })
        })();
        let draws = self
            .draws
            .iter()
            .map(|d| {
                json!({
                    "hero_slot":d.slot, "job":d.job, "curves":d.curves, "ordered":d.ordered,
                    "vertices":d.vertices, "instances":d.instances,
                    "vertex_references":u64::from(d.vertices)*u64::from(d.instances),
                })
            })
            .collect::<Vec<_>>();
        let status = if draws.is_empty() {
            "empty"
        } else if timing.is_none() {
            "unresolved"
        } else {
            "measured"
        };
        json!({"status":status,"draws":draws,"first_query":q,
            "begin_ms":timing.map(|t|t[0]), "end_ms":timing.map(|t|t[1]), "duration_ms":timing.map(|t|t[2])})
    }
}

/// Do not issue new passes or change their attachments. Pass timestamps
/// belong only to the exact pending query range for this frame.
pub(crate) fn observe<'a>(
    renderer: &Renderer,
    ts: Option<(&'a wgpu::QuerySet, u32)>,
    present: bool,
    draw: impl FnOnce(Option<wgpu::RenderPassTimestampWrites<'a>>, Option<&mut Record>),
) {
    let (Some(pending), Some((set, base))) = (&renderer.city_probe, ts) else {
        return draw(None, None);
    };
    if !requested() {
        return draw(None, None);
    }
    let mut pending = pending.lock().unwrap();
    let Some(frame) = pending.as_mut().filter(|f| {
        f.set.as_ref() == Some(set)
            && f.base == base
            && !f.lanes.is_empty()
            && f.scalp.is_none()
            && matches!(f.mode, Mode::VtWriterCost | Mode::Unsplit)
    }) else {
        return draw(None, None);
    };
    let start = frame.count();
    assert!(start + 2 <= MAX_Q);
    let mut record = Record::default();
    let stamps = present.then(|| {
        record.offset = Some(start);
        wgpu::RenderPassTimestampWrites {
            query_set: set,
            beginning_of_pass_write_index: Some(base + start),
            end_of_pass_write_index: Some(base + start + 1),
        }
    });
    draw(stamps, Some(&mut record));
    frame.scalp = Some(record);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coverage_uses_only_issued_work_and_its_own_query_pair() {
        let mut r = Record::default();
        assert_eq!(r.count(), 0);
        assert_eq!(r.report(&[], 1.)["status"], "absent");
        for q in [crate::QUERIES_PER_FRAME, crate::QUERIES_PER_FRAME + 4] {
            let mut ts = [100; MAX_Q as usize];
            ts[q as usize] = 111;
            ts[q as usize + 1] = 211;
            r.offset = Some(q);
            r.draws.clear();
            assert_eq!(r.count(), 2);
            assert_eq!(r.report(&ts, 1.)["status"], "empty");
            r.issued(2, 4, 111_789, true, 24, 447_156);
            let out = r.report(&ts, 1000.);
            assert_eq!(out["status"], "measured");
            assert_eq!(out["duration_ms"], 0.1);
            assert_eq!(out["draws"][0]["vertex_references"], 10_731_744);
            assert_eq!(out["draws"][0]["hero_slot"], 2);
            ts[q as usize + 1] = 110;
            assert_eq!(r.report(&ts, 1.)["status"], "unresolved");
            ts[q as usize + 1] = 0;
            assert_eq!(r.report(&ts, 1.)["status"], "unresolved");
            assert_eq!(r.report(&ts[..q as usize], 1.)["status"], "unresolved");
        }
    }
}
