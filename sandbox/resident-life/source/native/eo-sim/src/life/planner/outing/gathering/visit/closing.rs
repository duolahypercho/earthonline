//! An appointment is a promise to meet. Neither person owes the other
//! an overrun. Confirm the extra time after both lines were heard.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Goodbye {
    pub first: CitizenId,
    pub other: CitizenId,
    pub leaves: f64,
    pub follows: f64,
}
impl Goodbye {
    pub fn due(&self, id: CitizenId, t: f64) -> bool {
        t >= if id == self.first {
            self.leaves
        } else if id == self.other {
            self.follows
        } else {
            t
        }
    }
}

fn still_free(life: &LifeSim, c: &Citizen, end: u32, return_s: u32) -> bool {
    let Some(block) = c.schedule.get(c.active_block) else {
        return false;
    };
    c.active_block + 1 == c.schedule.len()
        && block.place_kind == PlaceKind::Home
        && block.place_id == c.home_place
        && !block.is_cashier_shift
        && !block.is_dog_walk
        && !life.resident_interrupted(c.id)
        && !life.household_asleep(c, f64::from(end) / 3600.)
        && life.household(c.id).is_none_or(|h| !h.carrying)
        && end.saturating_add(return_s) < discovery::SLEEP
        && life
            .daily_drives(c.id)
            .or_else(|| life.citizen_drives(c.id))
            .is_some_and(|v| v.energy > 0.10 && v.stress < 0.81 && v.schedule_pressure < 0.86)
}

fn can_spare(end: u32, remaining: f64, shared: f64, seconds: u32) -> bool {
    (120 == seconds || 180 == seconds)
        && end.saturating_add(seconds) < discovery::SLEEP
        && remaining >= 0.
        && remaining <= 60.
        && shared >= 60.
        && (shared + remaining + f64::from(seconds)).ceil() <= 1200.
}

pub(super) fn allowance(
    life: &LifeSim,
    net: &Network,
    ids: [&Traveler; 2],
    dest: PlaceId,
    window: Window,
    shared: f64,
    remaining: f64,
    others: impl Iterator<Item = capacity::Demand> + Clone,
) -> Option<u32> {
    let a = ids[0].current(life)?;
    let b = ids[1].current(life)?;
    if !life.flexible_evening(a) || !life.flexible_evening(b) || !usable(life, net, dest) {
        return None;
    }
    let p = life.places.get(dest)?;
    let travel = [
        discovery::walk(life, net, a, dest)?,
        discovery::walk(life, net, b, dest)?,
    ];
    let longest = if a.personality.sociability.min(b.personality.sociability) > 0.55 {
        180
    } else {
        120
    };
    [longest, 120].into_iter().find(|&seconds| {
        if !can_spare(window.end, remaining, shared, seconds) {
            return false;
        }
        let end = window.end + seconds;
        (window.end..=end)
            .step_by(30)
            .all(|s| p.is_open(f64::from(s) / 3600.))
            && still_free(life, a, end, travel[0])
            && still_free(life, b, end, travel[1])
            && capacity::fits(life, capacity::Demand {
                destination: dest, window: Window { start: window.end, end }, seats: ids.len(),
            }, others.clone())
    })
}

pub(super) fn goodbye(
    life: &LifeSim,
    ids: [&Traveler; 2],
    order: (u32, u32),
    time: f64,
    remaining: f64,
) -> Option<Goodbye> {
    let i = usize::from(order.0 != ids[0].cid);
    if ids[i].cid != order.0 || ids[1 - i].cid != order.1 || remaining < 0. {
        return None;
    }
    let a = ids[i].current(life)?;
    let b = ids[1 - i].current(life)?;
    if !life.flexible_evening(a) || !life.flexible_evening(b) {
        return None;
    }
    let pause = (0.65 + 1.2 * f64::from(a.personality.patience)).min(remaining);
    let leaves = time + pause;
    let follows = (leaves + 1.4 + 1.6 * f64::from(b.personality.patience)).min(time + remaining);
    Some(Goodbye {
        first: a.id,
        other: b.id,
        leaves,
        follows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_closing_request_can_break_the_sleep_or_transcript_limit() {
        assert!(can_spare(21 * 3600 + 45 * 60, 52., 852., 180));
        assert!(!can_spare(21 * 3600 + 58 * 60, 52., 852., 120));
        assert!(!can_spare(20 * 3600, 34., 1012., 180));
        assert!(!can_spare(20 * 3600, 58., 40., 120));
        assert!(!can_spare(20 * 3600, 58., 760., 600));
    }
    #[test]
    fn a_response_can_end_after_the_speaker_moves() {
        let r = Goodbye {
            first: 32,
            other: 19,
            leaves: 22.5,
            follows: 24.7,
        };
        assert!(!r.due(32, 22.49) && !r.due(19, 22.49));
        assert!(r.due(32, 22.50) && !r.due(19, 24.699));
        assert!(r.due(19, 24.70));
    }
}
