//! Persistent memories describe only invitations actually communicated
//! to the other resident and time witnessed together. A decline, lost
//! route or silent table is never recorded as a conversation.
use super::*;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
pub(super) mod topics;
mod lunch;
pub(super) use lunch::LunchChat;
pub(in crate::life::planner::outing) use lunch::{forget_lunch, heard_lunch, validate_lunch};

const RETAIN: usize = 48;
const RECALL_LIMIT: usize = 320;

fn is_false(value: &bool) -> bool {
    !*value
}
#[derive(PartialEq, Eq, Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Experience {
    Declined,
    Cancelled,
    Missed,
    Together,
    Talked,
}

#[derive(PartialEq, Eq, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Record {
    pub(in crate::life::planner::outing) day: Day,
    pub(super) host: u32,
    pub(super) guest: u32,
    pub(super) destination: PlaceId,
    pub(super) building: String,
    pub(super) starts: u32,
    pub(super) result: Experience,
    pub(super) together_s: u32,
    pub(super) lines: [u16; 2],
    /// A witnessed interruption of a delivered line, independent of any
    /// later completed exchange. Neither its source nor a motive is known.
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) interrupted: bool,
    #[serde(default, skip_serializing_if = "topics::Topics::is_empty")]
    pub(super) topics: topics::Topics,
    /// Only heard words. The pair did not agree to a time or a destination.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub(super) follow_up: Option<Interest>,
    /// A finished question and reply. A private reply carries no address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) lunch_chat: Option<LunchChat>,
}

#[derive(PartialEq, Eq, Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Interest {
    pub(super) asked: u32,
    pub(super) replied: u32,
    pub(super) open: bool,
}

impl Interest {
    fn private_recall(self,speaker:u32)->&'static str {
        match (self.asked==speaker,self.open) {
            (true,true)=>" You asked about meeting again. They sounded interested. Nothing was booked.",
            (true,false)=>" You asked about meeting again. They were unsure. Nothing was booked.",
            (false,true)=>" They asked about meeting again. You sounded interested. Nothing was booked.",
            (false,false)=>" They asked about meeting again. You were unsure. Nothing was booked.",
        }
    }
}

pub(in crate::life::planner::outing) fn validate(
    life: &LifeSim,
    ids: &[u32],
    history: &[Record],
) -> Result<()> {
    ensure!(history.len() <= RETAIN, "too many social visits");
    for (i, x) in history.iter().enumerate() {
        ensure!(
            ids.contains(&x.host) && ids.contains(&x.guest) && x.host != x.guest,
            "social visit is not bound to two residents"
        );
        ensure!(
            (-1..=i64::from(u32::MAX)).contains(&x.day)
                && (17 * 3600..22 * 3600).contains(&x.starts)
                && x.together_s <= 1200
                && x.lines.iter().all(|n| *n <= 500),
            "invalid gathering time or transcript count"
        );
        ensure!(
            life.places
                .get(x.destination)
                .is_some_and(|p| p.kind == PlaceKind::Bar
                    && !x.building.is_empty()
                    && p.building_id == x.building),
            "meeting address changed"
        );
        let spoken = x.lines.iter().all(|n| *n > 0);
        let valid = match x.result {
            Experience::Declined | Experience::Cancelled | Experience::Missed => {
                x.together_s == 0 && x.lines == [0, 0]
            }
            Experience::Together => !spoken && (x.together_s > 0 || x.lines != [0, 0]),
            Experience::Talked => spoken,
        };
        ensure!(valid, "invalid gathering result");
        ensure!(x.topics.valid(x), "invalid completed conversation subjects");
        ensure!(x.topics.has_lunch_chat() == x.lunch_chat.is_some(),
            "lunch conversation missing its completed exchange");
        if let Some(chat) = x.lunch_chat {
            ensure!(chat.participants(x, life).is_some(), "unheard or misattributed lunch exchange");
        }
        if let Some(f)=x.follow_up {
            ensure!(x.result==Experience::Talked && x.topics.has_return_question()
                && ((f.asked,f.replied)==(x.host,x.guest) || (f.asked,f.replied)==(x.guest,x.host)),
                "unheard or misattributed suggestion to meet again");
        }
        ensure!(
            !x.interrupted
                || (matches!(x.result, Experience::Together | Experience::Talked)
                    && x.lines.iter().any(|&n| n > 0)),
            "interruption without an observed conversation"
        );
        ensure!(
            i == 0 || history[i - 1].day <= x.day,
            "reordered social visits"
        );
        ensure!(
            !history[..i]
                .iter()
                .rev()
                .take_while(|v| v.day == x.day)
                .any(|v| v.host.min(v.guest) == x.host.min(x.guest)
                    && v.host.max(v.guest) == x.host.max(x.guest)),
            "repeated invitation to the same person"
        );
    }
    Ok(())
}

pub(super) fn add(history: &mut Vec<Record>, new: Record) {
    if history.len() == RETAIN {
        history.remove(0);
    }
    history.push(new);
}

impl Outings {
    /// A passing speaker needs only the date of a shared conversation.
    /// Never export a meeting's venue, contents, other guests or decisions.
    pub(in crate::life::planner) fn previous_chat(
        &self, life: &LifeSim, a: &Citizen, b: &Citizen, hour: f64, time: f64,
    ) -> Option<Day> {
        if !self.history || !Arc::ptr_eq(&self.catalog, &life.places)
            || !hour.is_finite() || !time.is_finite() || a.id == b.id
            || ![a, b].iter().all(|c| self.residents.iter().any(|r| r.matches(c)))
        {
            return None;
        }
        let today = day(hour, time).saturating_add(self.day_offset);
        self.socials.iter().rev().find(|v| {
            v.day < today && v.result == Experience::Talked && v.lines.iter().all(|&n| n > 0)
                && ((v.host, v.guest) == (a.id, b.id) || (v.host, v.guest) == (b.id, a.id))
        }).map(|v| v.day)
    }
}

pub(super) fn recall(
    history: &[Record],
    today: Day,
    speaker: CitizenId,
    group: &[CitizenId],
) -> String {
    history
        .iter()
        .rev()
        .filter(|v| v.day < today)
        .filter_map(|v| {
            let peer = if v.host == speaker {
                v.guest
            } else if v.guest == speaker {
                v.host
            } else {
                return None;
            };
            if !group.contains(&peer) {
                return None;
            }
            let text = match v.result {
                Experience::Declined if v.host == speaker => "they declined your invitation".into(),
                Experience::Declined => "you declined their invitation".into(),
                Experience::Cancelled => "the plan was cancelled".into(),
                Experience::Missed => "you planned to meet but did not see one another".into(),
                Experience::Together => format!(
                    "you met for {} minutes without a two-way conversation",
                    v.together_s / 60
                ),
                Experience::Talked => format!(
                    "you met for {} minutes and exchanged {} lines",
                    v.together_s / 60,
                    u32::from(v.lines[0]) + u32::from(v.lines[1])
                ),
            };
            let cut = if v.interrupted {
                " Your chat was interrupted."
            } else {
                ""
            };
            let interest=v.follow_up.map_or("", |f| f.private_recall(speaker));
            Some(format!(
                "{} day(s) ago with resident {peer}, {text}.{cut}{interest}",
                today - v.day
            ))
        })
        .take(3)
        .fold(String::new(), |mut context, text| {
            // The invitation reader accepts 320 characters. Keep whole
            // facts, most recent first, rather than clipping an outcome.
            if context.len() + usize::from(!context.is_empty()) + text.len() <= RECALL_LIMIT {
                if !context.is_empty() {
                    context.push(' ');
                }
                context.push_str(&text);
            }
            context
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passing_recognition_requires_a_prior_completed_chat_with_this_listener() {
        use crate::life::planner::greeting::contact;
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let ids = [life.citizens[0].id, life.citizens[1].id, life.citizens[2].id];
        let config = WorldMindConfig::with_endpoint(crate::world_mind::DEFAULT_LLM_ENDPOINT_URL);
        life.enable_planner(config).unwrap();
        life.set_outing_residents(&ids).unwrap();
        let mut planner = life.planner.take().unwrap();
        let outings = planner.outings.as_mut().unwrap();
        let [a, b, other] = [&life.citizens[0], &life.citizens[1], &life.citizens[2]];
        let mut visit = Record {
            day: 2, host: b.id, guest: a.id, destination: 0, building: "private".into(),
            starts: 77400, result: Experience::Missed, together_s: 0, lines: [0, 0],
            interrupted: false, topics: Default::default(), follow_up: None, lunch_chat: None,
        };
        let previous = |o: &Outings, x: &Citizen, y: &Citizen| {
            o.previous_chat(&life, x, y, 9., 9. * 3600.)
        };
        outings.day_offset = 4;
        for result in [Experience::Missed, Experience::Cancelled, Experience::Declined, Experience::Together] {
            visit.result = result;
            visit.lines = if result == Experience::Together { [1, 0] } else { [0, 0] };
            outings.socials = vec![visit.clone()];
            assert_eq!(previous(outings, a, b), None);
        }
        visit.result = Experience::Talked;
        visit.lines = [2, 1];
        visit.interrupted = true;
        outings.socials = vec![visit.clone()];
        assert_eq!(previous(outings, a, b), Some(2));
        assert_eq!(previous(outings, b, a), Some(2));
        assert_eq!(previous(outings, a, other), None);
        let mut newer = visit.clone();
        newer.day = 3;
        newer.result = Experience::Missed;
        newer.lines = [0, 0];
        outings.socials.push(newer);
        assert_eq!(previous(outings, a, b), Some(2));
        let selected = contact(Some(outings), &life, a, &[other, b], 9., 9. * 3600.);
        assert_eq!(selected.listener, b.id);
        assert_eq!(selected.previous_chat_day, Some(2));
        let prompt = selected.prompt();
        assert!(prompt.contains("You two talked before"));
        assert!(!prompt.contains("private") && !prompt.contains("missed"));
        assert!(!prompt.contains(&format!("id={}", other.id)));
        outings.history = false;
        assert_eq!(previous(outings, a, b), None);
        let hidden = contact(Some(outings), &life, a, &[b], 9., 9. * 3600.);
        assert!(!hidden.prompt().contains("talked before"));
        outings.history = true;
        outings.day_offset = 2;
        assert_eq!(previous(outings, a, b), None);
    }

    #[test]
    fn interrupted_visits_keep_legacy_snapshots_and_private_recall() {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let ids = [life.citizens[0].id, life.citizens[1].id];
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Bar;
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        let legacy = serde_json::json!({
            "day":2,"host":ids[0],"guest":ids[1],"destination":0,"building":"cafe",
            "starts":77400,"result":"together","together_s":907,"lines":[0,1]
        });
        let mut record: Record = serde_json::from_value(legacy.clone()).unwrap();
        assert!(!record.interrupted);
        assert_eq!(serde_json::to_value(&record).unwrap(), legacy);
        record.interrupted = true;
        let bytes = serde_json::to_vec(&record).unwrap();
        let restored: Record = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored, record);
        validate(&life, &ids, std::slice::from_ref(&restored)).unwrap();
        for id in ids {
            let words = recall(std::slice::from_ref(&restored), 3, id, &ids);
            assert!(words.contains("without a two-way conversation"));
            assert!(words.ends_with("Your chat was interrupted."));
            assert!(!words.contains("player"));
            assert!(recall(std::slice::from_ref(&restored), 2, id, &ids).is_empty());
            assert!(recall(std::slice::from_ref(&restored), 3, id, &[id]).is_empty());
        }
        assert!(recall(std::slice::from_ref(&restored), 3, 999, &ids).is_empty());
        record.result = Experience::Talked;
        record.lines = [6, 6];
        validate(&life, &ids, std::slice::from_ref(&record)).unwrap();
        assert!(
            recall(std::slice::from_ref(&record), 3, ids[0], &ids)
                .contains("exchanged 12 lines. Your chat was interrupted.")
        );
        record.topics.add("again");
        let mut interest=Interest {asked:ids[1], replied:ids[0], open:true};
        record.follow_up=Some(interest);
        validate(&life,&ids,std::slice::from_ref(&record)).unwrap();
        let saved=serde_json::to_vec(&record).unwrap();
        let restored:Record=serde_json::from_slice(&saved).unwrap();
        assert_eq!(restored,record);
        let history=std::slice::from_ref(&restored);
        assert!(recall(history,3,ids[0],&ids).contains("You sounded interested. Nothing was booked."));
        assert!(recall(history,3,ids[1],&ids).contains("They sounded interested."));
        assert!(recall(history,3,ids[1],&[ids[1]]).is_empty());
        assert!(recall(history,2,ids[1],&ids).is_empty());
        interest.open=false;
        record.follow_up=Some(interest);
        assert!(recall(std::slice::from_ref(&record),3,ids[0],&ids).contains("You were unsure."));
        interest.asked=ids[0];
        record.follow_up=Some(interest);
        assert!(validate(&life,&ids,std::slice::from_ref(&record)).is_err());
        record.follow_up=restored.follow_up;
        record.topics=Default::default();
        assert!(validate(&life,&ids,std::slice::from_ref(&record)).is_err());
        record.follow_up=None;
        record.result = Experience::Together;
        record.lines = [0, 0];
        assert!(validate(&life, &ids, std::slice::from_ref(&record)).is_err());
        record.result = Experience::Missed;
        record.together_s = 0;
        assert!(validate(&life, &ids, std::slice::from_ref(&record)).is_err());
    }

    #[test]
    fn the_recall_budget_keeps_whole_most_recent_interruption_facts() {
        let records: Vec<_> = (0..4)
            .map(|day| Record {
                day,
                host: 7,
                guest: u32::MAX - 2,
                destination: 5,
                building: "bar".into(),
                starts: 77400,
                result: Experience::Together,
                together_s: 907,
                lines: [1, 0],
                interrupted: true,
                topics: Default::default(), follow_up: None, lunch_chat: None,
            })
            .collect();
        let text = recall(&records, i64::from(u32::MAX), 7, &[7, u32::MAX - 2]);
        assert!(text.len() <= RECALL_LIMIT);
        assert!(text.starts_with("4294967292 day(s) ago"));
        assert!(text.ends_with("Your chat was interrupted."));
        assert!(text.matches("day(s)").count() <= 3);
        assert_eq!(
            text.matches("day(s)").count(),
            text.matches("interrupted.").count()
        );
    }

    #[test]
    fn recall_belongs_only_to_participants_and_respects_refusals() {
        let mut m = vec![Record {
            day: 2,
            host: 12,
            guest: 4,
            destination: 44,
            building: "block".into(),
            starts: 76400,
            result: Experience::Declined,
            together_s: 0,
            lines: [0, 0],
            interrupted: false,
            topics: Default::default(), follow_up: None, lunch_chat: None,
        }];
        assert!(recall(&m, 2, 12, &[12, 4]).is_empty());
        assert!(recall(&m, 3, 17, &[4, 17]).is_empty());
        assert!(recall(&m, 3, 12, &[12, 4]).contains("they declined"));
        assert!(recall(&m, 3, 4, &[12, 4]).contains("you declined"));
        assert!(recall(&m, 3, 4, &[4, 6]).is_empty());
        m[0].result = Experience::Talked;
        m[0].lines = [2, 1];
        m[0].together_s = 385;
        assert!(recall(&m, 3, 4, &[12, 4]).contains("6 minutes and exchanged 3 lines"));
    }
}
