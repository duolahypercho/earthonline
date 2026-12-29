//! A finishing request may briefly own the final permit after its consumer
//! has moved on. A subsequent diner can try again without blocking a step,
//! submitting a second copy or resetting the original response deadline.
use std::time::{Duration, Instant};

const INTERVAL: Duration = Duration::from_millis(100);
const LIMIT: Duration = Duration::from_millis(1500);

#[derive(Default)]
pub(super) struct Admission {
    first: Option<Instant>,
    next: Option<Instant>,
    pub(super) retries: u32,
}

pub(super) enum Slot {
    Wait,
    Expired,
    Try(Duration),
}

impl Admission {
    pub(super) fn slot(&self, now: Instant, budget: Duration) -> Slot {
        let elapsed = self.first.map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
        if elapsed >= LIMIT.min(budget) {
            Slot::Expired
        } else if self.next.is_some_and(|t| t > now) {
            Slot::Wait
        } else {
            Slot::Try(budget - elapsed)
        }
    }

    pub(super) fn blocked(&mut self, now: Instant) {
        self.first.get_or_insert(now);
        self.next = Some(now + INTERVAL);
        self.retries += 1;
    }

    pub(super) fn submitted(&mut self) {
        self.first = None;
        self.next = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_retries_deduct_time_and_never_extend_a_request() {
        let t = Instant::now();
        let budget = Duration::from_secs(14);
        let mut permits = Admission::default();
        assert!(matches!(permits.slot(t, budget), Slot::Try(d) if d == budget));
        permits.blocked(t);
        assert!(matches!(permits.slot(t + INTERVAL / 2, budget), Slot::Wait));
        assert!(matches!(permits.slot(t + INTERVAL, budget), Slot::Try(d) if d == budget - INTERVAL));
        permits.blocked(t + INTERVAL);
        assert!(matches!(permits.slot(t + INTERVAL * 2, INTERVAL * 2), Slot::Expired));
        assert!(matches!(permits.slot(t + LIMIT, budget), Slot::Expired));
        permits.submitted();
        assert!(matches!(permits.slot(t + LIMIT, budget), Slot::Try(d) if d == budget));
        assert_eq!(permits.retries, 2);
    }
}
