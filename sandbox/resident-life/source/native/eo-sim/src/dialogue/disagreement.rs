// SPDX-License-Identifier: Apache-2.0
//! An encounter establishes friction, not the cause or date of a dispute.
//! Respond to the last turn and to what the speaker can know right now.
use super::DialogueActorInput;

pub(super) fn line(
    actor: &DialogueActorInput,
    raw: bool,
    turn: u8,
    previous: Option<&str>,
    pick: impl Fn(&str, usize) -> usize,
) -> String {
    let prior = previous.unwrap_or_default().to_ascii_lowercase();
    let wants_space = [
        "space",
        "room",
        "back up",
        "back off",
        "away from me",
        "leave me alone",
    ]
    .iter()
    .any(|w| prior.contains(w));
    let pressed = actor.schedule_pressure > 0.7;
    let sharp = actor.personality.volatility > 0.55 || actor.personality.patience < 0.3;
    let options: &[&str] = match turn {
        0 if pressed && raw => &[
            "I don't have time for this crap.",
            "Damn it, I'm in a hurry.",
            "Not now. I've got somewhere to be.",
        ],
        0 if pressed => &[
            "I really don't have time for this.",
            "I'm in a hurry. Let me through.",
            "Can we skip this? I have to go.",
        ],
        0 if raw && sharp => &[
            "Back the hell up.",
            "Give me some damn space.",
            "You got a problem with me?",
            "Oh, hell. You.",
        ],
        0 if raw => &[
            "Can I get a damn minute to myself?",
            "I'm in no mood for this crap.",
            "Can we just leave each other the hell alone?",
        ],
        0 if sharp => &[
            "Back up a little, will you?",
            "What do you want?",
            "Give me some room.",
            "Do you have a problem with me?",
        ],
        0 if actor.in_venue => &[
            "Can we please avoid a scene in here?",
            "I'm trying to have a minute to myself.",
            "I'd like some space, please.",
        ],
        0 => &[
            "I really don't feel like talking to you.",
            "Please, just leave me alone.",
            "Can't we just stay out of each other's way?",
            "Oh. It's you.",
        ],
        1 if wants_space && raw => &[
            "Fine. Keep your damn distance too.",
            "All right, just back the hell off yourself.",
        ],
        1 if wants_space => &[
            "Fine. Give me some space too.",
            "All right. You do the same.",
            "You want space? So do I.",
        ],
        1 if prior.ends_with('?') && raw => &[
            "I don't want a damn thing from you.",
            "Hell, I'd be happy if you just left me alone.",
        ],
        1 if prior.ends_with('?') => &[
            "I just want you to leave me alone.",
            "All I want is a little peace.",
            "Can you keep your voice down?",
        ],
        1 if raw => &[
            "Then stop talking to me, for God's sake.",
            "What the hell do you want me to do?",
            "Save it. I don't need this crap.",
        ],
        1 => &[
            "Fine by me. Just keep your voice down.",
            "Then why are we even talking?",
            "Suit yourself.",
            "Can we just drop it?",
        ],
        2 if raw => &[
            "Fine, let's drop the whole damn thing.",
            "Great. Just stay the hell away from me.",
            "That's it. I've had enough of this crap.",
        ],
        2 if wants_space => &[
            "Gladly.",
            "Fine. That's what I want too.",
            "Sounds good to me.",
        ],
        2 if prior.ends_with('?') => &["Sure. Let's drop it.", "Fine by me.", "All right, enough."],
        2 => &[
            "Fine, then.",
            "I've had enough of this.",
            "Just stay out of my way.",
            "I'm done talking.",
        ],
        _ if raw => &[
            "About damn time.",
            "Good. I'm sick of this crap.",
            "Fine. To hell with it.",
        ],
        _ => &["Good.", "All right.", "We're done.", "Fine by me."],
    };
    options[pick("c", options.len())].to_owned()
}

#[cfg(test)]
mod tests {
    use super::super::tests::sample_actor;
    use super::*;

    #[test]
    fn argument_obeys_current_pressure_and_the_other_persons_request() {
        let mut a = sample_actor(42, [0., 0.]);
        a.in_venue = true;
        a.schedule_pressure = 0.95;
        assert!(line(&a, false, 0, None, |_, _| 0).contains("time"));
        a.schedule_pressure = 0.;
        for raw in [true, false] {
            for i in 0..10 {
                let choose = |_: &str, n| i % n;
                let ask = line(&a, raw, 1, Some("Give me some room."), choose);
                let other = line(&a, raw, 1, Some("What do you want?"), choose);
                assert_ne!(ask, other);
                let mut prior = None;
                for turn in 0..4 {
                    let msg = line(&a, raw, turn, prior.as_deref(), choose);
                    for detail in [
                        "yesterday",
                        "last week",
                        "always",
                        "the block",
                        "street",
                        "afternoon",
                    ] {
                        assert!(!msg.contains(detail), "{msg}");
                    }
                    prior = Some(msg);
                }
            }
        }
    }
}
