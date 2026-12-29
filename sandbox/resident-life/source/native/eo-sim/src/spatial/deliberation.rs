//! A slow proposal is evidence of a preference, not a reservation.
//! The fast caller supplies today's live availability and outstanding
//! commitments directly before acting. No inference or IO on this path.
use crate::world_mind::spatial::{
    SpatialIntent, SpatialOutcome, SpatialReply, SpatialRequest, SpatialStamp,
};
use serde::Serialize;

/// Time available for optional activity, after honouring any mandatory
/// travel budget. Unconstrained leisure is distinct from an unknown clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeTime {
    Unknown,
    Seconds(u32),
    Uncommitted,
}
#[derive(Clone, Copy, Debug)]
pub struct Now {
    pub stamp: SpatialStamp,
    pub listener: Option<u32>,
    pub free: FreeTime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Veto {
    NoDecision,
    Invalid,
    ChangedListener,
    Unavailable,
    NoTime,
    UnknownTime,
}

fn fits(free: FreeTime, seconds: Option<u32>) -> Result<(), Veto> {
    let seconds = seconds.ok_or(Veto::Unavailable)?;
    match free {
        FreeTime::Unknown if seconds != 0 => Err(Veto::UnknownTime),
        FreeTime::Seconds(budget) if seconds > budget => Err(Veto::NoTime),
        _ => Ok(()),
    }
}

/// A resident's existing commitment continues while a fresh choice is pending.
/// This is opportunity filtering only. Even a single remaining option does not
/// authorize a transaction, a detour or speech.
#[derive(Clone, Debug)]
pub struct Screened {
    pub request: SpatialRequest,
    pub excluded: Vec<(String, Veto)>,
}
impl Screened {
    /// Only spend a planning request on a choice or a considered reply.
    /// Reflexive acknowledgements are handled by the passage controller.
    pub fn needs_model(&self) -> bool {
        self.request.options.len() > 1
            || self.request.listener.is_some() && !self.request.options.is_empty()
    }
}

/// Run once on an interesting change in the resident's circumstances.
/// Leave current movement untouched. Recheck the result with admit() at use.
pub fn screen(
    mut request: SpatialRequest,
    now: Now,
    mut cost: impl FnMut(&str) -> Option<u32>,
) -> Result<Screened, Veto> {
    if request.stamp != now.stamp || !(1..=16).contains(&request.options.len()) {
        return Err(Veto::Invalid);
    }
    if request.listener != now.listener {
        return Err(Veto::ChangedListener);
    }
    // Preserve a stable option order and reject ambiguous IDs before filtering.
    for (i, option) in request.options.iter().enumerate() {
        if request.options[..i].iter().any(|o| o.id == option.id) {
            return Err(Veto::Invalid);
        }
    }
    let mut excluded = Vec::new();
    request
        .options
        .retain(|o| match fits(now.free, cost(&o.id)) {
            Ok(()) => true,
            Err(why) => {
                excluded.push((o.id.clone(), why));
                false
            }
        });
    Ok(Screened { request, excluded })
}

/// `cost` must recheck local facts, including permission and availability.
/// Return None if the action disappeared or cannot be verified. A zero cost
/// means the current commitment itself or another immediate action, never a
/// guess about the length of an unknown detour.
pub fn admit(
    reply: &SpatialReply,
    now: Now,
    cost: impl FnOnce(&str) -> Option<u32>,
) -> Result<&SpatialIntent, Veto> {
    let SpatialOutcome::Intent(ref intent) = reply.outcome else {
        return Err(Veto::NoDecision);
    };
    if reply.request.listener != now.listener {
        return Err(Veto::ChangedListener);
    }
    if reply.stamp != reply.request.stamp {
        return Err(Veto::Invalid);
    }
    let content = serde_json::to_string(intent).map_err(|_| Veto::Invalid)?;
    if reply.request.decode(&content, now.stamp) != reply.outcome {
        return Err(Veto::Invalid);
    }
    fits(now.free, cost(&intent.option))?;
    Ok(intent)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_mind::spatial::SpatialOption;
    fn example() -> (SpatialReply, Now) {
        let stamp = SpatialStamp {
            actor: 8,
            scope: 42,
            revision: 4,
            context: 9,
            tick: 22,
        };
        let request = SpatialRequest {
            stamp,
            max_age_ticks: 60,
            listener: None,
            goal: "I'm considering a break.".to_string(),
            route: vec![],
            obstacles: vec![],
            visible: vec![],
            options: vec![SpatialOption {
                id: "visit".into(),
                label: "Take a break".into(),
                route_m: 12.,
                status: "Space available".into(),
            }],
        };
        let outcome = request.decode(
            r#"{"option":"visit","reason":"There is a seat.","speech":null}"#,
            stamp,
        );
        (
            SpatialReply {
                stamp,
                request,
                outcome,
                llm_ms: 4.,
            },
            Now {
                stamp: SpatialStamp { tick: 23, ..stamp },
                listener: None,
                free: FreeTime::Seconds(480),
            },
        )
    }
    #[test]
    fn the_same_proposal_requires_current_permission_and_a_budget() {
        let (r, mut now) = example();
        assert_eq!(admit(&r, now, |_| Some(480)).unwrap().option, "visit");
        assert_eq!(admit(&r, now, |_| None), Err(Veto::Unavailable));
        now.free = FreeTime::Seconds(479);
        assert_eq!(admit(&r, now, |_| Some(480)), Err(Veto::NoTime));
        now.free = FreeTime::Unknown;
        assert_eq!(admit(&r, now, |_| Some(480)), Err(Veto::UnknownTime));
        assert!(admit(&r, now, |_| Some(0)).is_ok());
        now.free = FreeTime::Uncommitted;
        assert!(admit(&r, now, |_| Some(480)).is_ok());
    }
    #[test]
    fn avoid_inference_for_expired_options_but_preserve_conversation_and_recheck() {
        let (r, mut now) = example();
        let mut request = r.request.clone();
        now.stamp = request.stamp;
        let mut other = request.options[0].clone();
        other.id = "keep_walking".into();
        request.options.push(other);
        let cost = |id: &str| Some(if id == "visit" { 480 } else { 0 });
        let allowed = screen(request.clone(), now, cost).unwrap();
        assert!(allowed.needs_model());
        assert_eq!(allowed.request, request);
        now.free = FreeTime::Seconds(479);
        let late = screen(request.clone(), now, cost).unwrap();
        assert_eq!(late.excluded, vec![("visit".into(), Veto::NoTime)]);
        assert!(!late.needs_model());
        assert_eq!(late.request.options[0].id, "keep_walking");
        assert_eq!(admit(&r, now, cost), Err(Veto::NoTime));
        now.listener = Some(6);
        assert_eq!(
            screen(request.clone(), now, cost).unwrap_err(),
            Veto::ChangedListener
        );
        request.listener = now.listener;
        assert!(screen(request.clone(), now, cost).unwrap().needs_model());
        assert!(
            !screen(request.clone(), now, |_| None)
                .unwrap()
                .needs_model()
        );
        let mut ambiguous = request.clone();
        ambiguous.options.push(request.options[0].clone());
        assert_eq!(
            screen(ambiguous, now, |_| panic!("invalid before lookup")).unwrap_err(),
            Veto::Invalid
        );
        now.stamp.context += 1;
        assert_eq!(
            screen(request, now, |_| panic!("stale")).unwrap_err(),
            Veto::Invalid
        );
    }
    #[test]
    fn changes_after_a_successful_poll_also_invalidate_the_result() {
        let (r, now) = example();
        let fails = |n| {
            assert_eq!(
                admit(&r, n, |_| panic!("stale reply touched the world")),
                Err(Veto::Invalid)
            )
        };
        let mut n = now;
        n.stamp.actor += 1;
        fails(n);
        n = now;
        n.stamp.context += 1;
        fails(n);
        n = now;
        n.stamp.tick += 60;
        fails(n);
        assert_eq!(
            admit(
                &r,
                Now {
                    listener: Some(4),
                    ..now
                },
                |_| Some(0)
            ),
            Err(Veto::ChangedListener)
        );
        let mut forged = r.clone();
        if let SpatialOutcome::Intent(i) = &mut forged.outcome {
            i.option = "anything".into()
        }
        assert_eq!(admit(&forged, now, |_| Some(0)), Err(Veto::Invalid));
    }
}
