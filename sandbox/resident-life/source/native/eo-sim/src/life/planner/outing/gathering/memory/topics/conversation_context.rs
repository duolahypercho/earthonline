//! A return to the same room can acknowledge a shared visit. The topic
//! archive knows what was discussed, not who liked a chair or what they said.
use super::{Experience, Record, Subject};
use crate::life::planner::outing::gathering::{CitizenId, Day, LifeSim, Outings, PlaceId, talk};

fn repeated_comfort(
    history: &[Record],
    today: Day,
    ids: [CitizenId; 2],
    destination: PlaceId,
    building: &str,
) -> Option<bool> {
    if ids[0] == ids[1] || building.is_empty() {
        return None;
    }
    // A later shared visit supersedes any older conversation, even when
    // that visit was quiet or predates topic tracking.
    let row = history.iter().rev().find(|row| {
        row.day < today
            && matches!(row.result, Experience::Talked | Experience::Together)
            && ([row.host, row.guest] == ids || [row.guest, row.host] == ids)
    })?;
    (row.result == Experience::Talked
            && row.destination == destination
            && row.building == building
            && row.together_s > 0
            && row.lines.iter().all(|&n| n > 0)
            && row.topics.valid(row)
            && row.topics.0.contains(&Subject::Comfort))
        .then_some(today.checked_sub(row.day) == Some(1))
}

/// Ask only after both residents and their visit have been admitted. This
/// is permission to rephrase a native turn, never a reason to start one.
/// The return value distinguishes yesterday from an older shared visit.
pub(in crate::life::planner::outing::gathering) fn returning_comfort(
    life: &LifeSim,
    o: &Outings,
    indices: [usize; 2],
    today: Day,
) -> Option<bool> {
    if !o.history || !o.accepting || indices[0] == indices[1] {
        return None;
    }
    let [Some(a), Some(b)] = indices.map(|i| life.citizens.get(i)) else { return None };
    if a.walker_id == b.walker_id || !indices.into_iter().zip([a, b]).all(|(i, c)| {
        o.residents.iter().any(|r| r.index == i && r.matches(c))
    }) {
        return None;
    }
    let (room, place, first) = talk::seat(life, a)?;
    let (other, destination, second) = talk::seat(life, b)?;
    if room != other || place != destination || first == second {
        return None;
    }
    let p = life.places.get(place)?;
    repeated_comfort(&o.socials, today, [a.id, b.id], place, &p.building_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared() -> Record {
        let mut record = Record {
            day: 3, host: 1, guest: 2, destination: 4, building: "lounge".into(),
            starts: 77400, result: Experience::Talked, together_s: 850,
            lines: [3, 3], interrupted: true, topics: Default::default(),
            follow_up: None, lunch_chat: None,
        };
        record.topics.add("energy");
        record.topics.add("comfort");
        record.topics.add("quiet");
        record
    }

    #[test]
    fn a_completed_mid_visit_topic_survives_restart_in_either_order() {
        let record = shared();
        let written = serde_json::to_string(&record).unwrap();
        let restored: Record = serde_json::from_str(&written).unwrap();
        for ids in [[1, 2], [2, 1]] {
            assert_eq!(repeated_comfort(std::slice::from_ref(&restored), 4, ids, 4, "lounge"), Some(true));
            assert_eq!(repeated_comfort(std::slice::from_ref(&restored), 6, ids, 4, "lounge"), Some(false));
        }
        for ids in [[1, 3], [2, 2]] {
            assert!(repeated_comfort(std::slice::from_ref(&restored), 4, ids, 4, "lounge").is_none());
        }
        assert!(repeated_comfort(&[restored.clone()], 3, [1, 2], 4, "lounge").is_none());
        assert!(repeated_comfort(&[restored.clone()], 4, [1, 2], 4, "other").is_none());
        assert!(repeated_comfort(&[restored], 4, [1, 2], 5, "lounge").is_none());
    }

    #[test]
    fn no_topic_or_a_newer_silent_visit_cannot_supply_an_old_answer() {
        let old = shared();
        let mut later = old.clone();
        later.day = 4;
        later.topics = Default::default();
        let recall = |r: &Record| repeated_comfort(&[old.clone(), r.clone()], 5, [1, 2], 4, "lounge");
        assert_eq!(recall(&later), None);
        later.result = Experience::Together;
        later.lines = [1, 0];
        assert_eq!(recall(&later), None);
        later.result = Experience::Cancelled;
        later.lines = [0, 0];
        later.together_s = 0;
        later.interrupted = false;
        assert_eq!(recall(&later), Some(false));
        let mut partial = old;
        partial.lines = [3, 1];
        assert!(repeated_comfort(&[partial], 4, [1, 2], 4, "lounge").is_none());
    }
}
