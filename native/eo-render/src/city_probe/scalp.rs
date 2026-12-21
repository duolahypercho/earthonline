//! Optional direct timing of the existing post-resolve coverage pass.
//! These endpoints occupy spare diagnostic slots after all city queries.
//! An absent draw is reported explicitly and does not reserve a query.
use super::{MAX_Q, Mode, Renderer};
use serde_json::{Value, json};
use std::sync::OnceLock;

mod paired;
pub(crate) mod study;

fn requested() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("EO_LAB_SCALP_TIMES").as_deref() == Ok("1"))
}

pub(crate) fn compares() -> bool {
    study::study() == Some(study::Study::Compare)
}

pub(crate) fn validate(metal_city: bool) -> anyhow::Result<()> {
    if std::env::var_os("EO_LAB_SCALP_STUDY").is_none() {
        return Ok(());
    }
    anyhow::ensure!(
        metal_city && study::study().is_some(),
        "EO_LAB_SCALP_STUDY requires a valid study, Metal city classes, scalp timers, vt-writer-cost and no VT copy or batching"
    );
    Ok(())
}

#[derive(Default)]
pub(crate) struct Record {
    offset: Option<u32>,
    draws: Vec<Draw>,
    pub(crate) request: u8,
    pub(crate) private: bool,
    pair: Option<Box<paired::Comparison>>,
    unsupported_pair: bool,
    stream: Option<wgpu::Buffer>,
    indices: Option<wgpu::Buffer>,
}

struct Draw {
    slot: u32,
    job: u32,
    curves: u32,
    ordered: bool,
    vertices: u32,
    instances: u32,
    applied: u8,
    live_dom_slot: Option<u32>,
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
            applied: 0,
            live_dom_slot: None,
        });
    }

    pub(crate) fn ordered(
        &mut self,
        applied: u8,
        live_dom_slot: Option<u32>,
        stream: &wgpu::Buffer,
        indices: Option<&wgpu::Buffer>,
    ) {
        let draw = self.draws.last_mut().expect("submitted ordered draw");
        draw.applied = applied;
        draw.live_dom_slot = live_dom_slot;
        if compares() {
            self.stream = Some(stream.clone());
            self.indices = indices.cloned();
        }
    }

    pub(super) fn count(&self) -> u32 {
        2 * (u32::from(self.offset.is_some()) + u32::from(self.pair.is_some()))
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
                    "applied":d.applied, "dom_slot":d.live_dom_slot,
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
        let trial = self.pair.as_ref().map(|pair| {
            json!({
                "private_first": pair.private_first,
                "contrast": pair.private.report(ts, period_ns),
                "proof": pair.proof(self),
            })
        });
        json!({"status":status,"draws":draws,"first_query":q,
            "private":self.private, "requested_mask":self.request, "paired":trial,
            "unsupported_pair":self.unsupported_pair,
            "begin_ms":timing.map(|t|t[0]), "end_ms":timing.map(|t|t[1]), "duration_ms":timing.map(|t|t[2])})
    }
}

/// A trial owns the same frame and no additional temporal state. In all
/// cases submit the normal pass exactly once. The private pass has its
/// own color texture, read-only depth and no portrait counter.
pub(crate) fn observe(
    renderer: &Renderer,
    ts: Option<(&wgpu::QuerySet, u32)>,
    hero: Option<&crate::people_hero::PeopleHeroGpu>,
    enc: &mut wgpu::CommandEncoder,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
) {
    let ordinary = |enc: &mut wgpu::CommandEncoder| {
        if let Some(hero) = hero {
            hero.draw_resolved_scalp(enc, &renderer.look, color, depth, None, None);
        }
    };
    let (Some(pending), Some((set, base))) = (&renderer.city_probe, ts) else {
        return ordinary(enc);
    };
    if !requested() {
        return ordinary(enc);
    }
    let mut pending = pending.lock().unwrap();
    let Some(frame) = pending.as_mut().filter(|f| {
        f.set.as_ref() == Some(set)
            && f.base == base
            && !f.lanes.is_empty()
            && f.scalp.is_none()
            && matches!(f.mode, Mode::VtWriterCost | Mode::Unsplit)
    }) else {
        return ordinary(enc);
    };
    let Some(hero) = hero else {
        frame.scalp = Some(Record::default());
        return;
    };
    let start = frame.count();
    let (mask, contrast) = study::study().map_or((0, None), |s| s.plan(frame.id));
    let mut real = Record {
        request: mask,
        ..Default::default()
    };
    let mut comparison = contrast.and_then(|(request, private_first)| {
        let private = Record {
            request,
            private: true,
            ..Default::default()
        };
        paired::Comparison::prepare(
            &renderer.look.device,
            enc,
            color,
            depth,
            private,
            private_first,
        )
    });
    real.unsupported_pair = contrast.is_some() && comparison.is_none();
    let mut next = start;
    let mut issue =
        |enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, rec: &mut Record| {
            assert!(next + 2 <= MAX_Q);
            rec.offset = Some(next);
            let stamps = wgpu::RenderPassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: Some(base + next),
                end_of_pass_write_index: Some(base + next + 1),
            };
            next += 2;
            hero.draw_resolved_scalp(enc, &renderer.look, target, depth, Some(stamps), Some(rec));
        };
    if let Some((pair, dst)) = &mut comparison {
        if pair.private_first {
            issue(enc, dst, &mut pair.private);
        }
    }
    issue(enc, color, &mut real);
    if let Some((mut pair, dst)) = comparison {
        if !pair.private_first {
            issue(enc, &dst, &mut pair.private);
        }
        pair.finish(enc, color, &dst, depth, &real);
        real.pair = Some(Box::new(pair));
    }
    frame.scalp = Some(real);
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
