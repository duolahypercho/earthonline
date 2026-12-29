//! Keep a passing remark bound to one listener and their shared experience.
use super::*;

pub(super) struct Contact<'a> {
    pub(super) listener: CitizenId,
    pub(super) previous_chat_day: Option<i64>,
    familiar: bool,
    addressed: Option<&'a str>,
}

impl Contact<'_> {
    pub(super) fn recognized(&self) -> bool {
        self.addressed.is_some() || self.previous_chat_day.is_some() || self.familiar
    }

    pub(super) fn prompt(&self) -> String {
        let id = self.listener;
        let mut text = format!("Nearby id={id} walks past you. ");
        if let Some(line) = self.addressed {
            text.push_str(&format!("They just said {line:?} to you. Reply briefly or stay quiet."));
        } else if self.previous_chat_day.is_some() {
            text.push_str("You two talked before. Greet them again in a few words or stay quiet.");
        } else if self.familiar {
            text.push_str("You know each other. Offer a short greeting or stay quiet.");
        } else {
            text.push_str("Offer a brief greeting or stay quiet.");
        }
        text.push_str(&format!(r#" To speak, use {{"choice":"say {id}","line":"..."}}."#));
        text
    }
}

pub(super) fn contact<'a>(
    outings: Option<&outing::Outings>, life: &'a LifeSim, c: &Citizen,
    nearby: &[&Citizen], hour: f64, time: f64,
) -> Contact<'a> {
    // Only a direct, live line can take priority over an earlier visit.
    // A preview, another listener's conversation or a cut is not a reply cue.
    let addressed = life.dialogue.audible_events()
        .filter(|e| {
            !e.lookahead_prebuffer && !e.interrupt_speaker && !e.text.is_empty()
                && e.listener_id == Some(c.id) && e.started_at_s <= time
                && nearby.iter().any(|b| b.id == e.speaker_id)
                && !life.dialogue.recent_events().any(|cut| {
                    cut.speaker_id == e.speaker_id && cut.interrupt_speaker
                        && cut.utterance_id > e.utterance_id
                })
        })
        .last();
    let mut best = None;
    for b in nearby {
        let previous_chat_day = outings.and_then(|o| o.previous_chat(life, c, b, hour, time));
        let familiar = life.social.graph.get(c.id, b.id).is_some_and(|edge| {
            edge.effective_affinity() >= crate::social::FRIENDLY_AFFINITY_THRESHOLD
        });
        let line = addressed.filter(|e| e.speaker_id == b.id).map(|e| e.text.as_str());
        let rank = (line.is_some(), previous_chat_day, familiar);
        // The caller supplies nearest first. Keep that order for equal evidence.
        if best.as_ref().is_none_or(|(prior, _)| rank > *prior) {
            best = Some((rank, Contact {
                listener: b.id, previous_chat_day, familiar, addressed: line,
            }));
        }
    }
    best.expect("passing prompt requires a nearby listener").1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passing_greeting_allows_recognition_without_claiming_an_invitation() {
        for line in ["Hi again!", "Hey again!", "Good to see you again!", "Nice seeing you again!"] {
            assert!(allowed(line, true));
            assert!(!allowed(line, false));
        }
        for line in ["Morning!", "Good to see you!", "How's it going?"] {
            assert!(allowed(line, true) && allowed(line, false));
        }
        for line in ["You stood me up!", "We booked a table!", "Missed you yesterday!",
                     "Thanks for inviting me!", "See you again tonight!", "Our table is ready!"] {
            assert!(!allowed(line, true), "unsupported greeting: {line}");
        }
    }

    #[test]
    fn passing_greeting_only_names_the_addressee_and_permits_silence() {
        let contact = Contact {
            listener: 47, previous_chat_day: Some(13), familiar: false, addressed: None,
        };
        let prompt = contact.prompt();
        assert!(prompt.contains("say 47") && prompt.contains("stay quiet"));
        assert!(prompt.contains("talked before") && !prompt.contains("13"));
        let reply = Contact { addressed: Some("Morning!"), ..contact }.prompt();
        assert!(reply.contains("Morning!") && reply.contains("stay quiet"));
        assert!(!reply.contains("talked before"));
    }
}

/// A shared chat supports simple recognition, never a specific invitation,
/// a promise, a date or an account of what the other resident did.
pub(super) fn allowed(line: &str, talked: bool) -> bool {
    let words: Vec<_> = line.split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| !w.is_empty()).map(str::to_ascii_lowercase).collect();
    if words.iter().any(|w| matches!(w.as_str(),
        "book" | "booked" | "booking" | "invite" | "invited" | "inviting" | "invitation" | "cancelled"
        | "canceled" | "declined" | "missed" | "stood" | "yesterday" | "remember"
        | "met" | "talked" | "chatted" | "shared" | "together" | "our"
    )) || words.windows(2).any(|w| matches!((w[0].as_str(), w[1].as_str()),
        ("last", "night" | "week" | "time") | ("welcome", "back") | ("long", "time")
    )) {
        return false;
    }
    if !words.iter().any(|w| w == "again") {
        return true;
    }
    if !talked {
        return false;
    }
    let words: Vec<_> = words.iter().map(String::as_str).collect();
    matches!(words.as_slice(),
        ["hi" | "hey" | "hello" | "morning", "again"]
        | ["good" | "nice" | "great" | "lovely", "to", "see", "you", "again"]
        | ["good" | "nice" | "great" | "lovely", "seeing", "you", "again"]
    )
}
