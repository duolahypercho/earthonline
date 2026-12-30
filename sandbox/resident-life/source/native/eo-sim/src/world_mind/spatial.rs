//! Optional, slow decisions about a resident's plans. An observation and its
//! menu belong to one resident, one place and one moment. The model can choose
//! a purpose, explain it and suggest a line to say. The caller still checks
//! availability, time, listeners and the path before acting.
//!
//! For example, the goal can be "Lunch break. My shift starts in 12 minutes.
//! Yesterday I waited too long for a table." Offer "wait" and "leave" with
//! their current costs and availability. A possible reply is
//! `{"option":"leave","reason":"My shift starts soon.","speech":null}`.
//! A changed shift, a newly free table or a different resident invalidates
//! the pending request. The simulation continues its ordinary plan meanwhile.

use std::sync::{Arc, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    RequestOwner, WorldMindConfig, completion_content, decode_exchange, parse_http_url, short,
};

/// Trusted simulation metadata. Keep the context stable during ordinary motion,
/// but change it whenever the goal, available choices or relevant facts change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialStamp {
    pub actor: u32,
    pub scope: u64,
    pub revision: u64,
    pub context: u64,
    pub tick: u64,
}

/// A perceived fact in the resident's frame. Right and up are positive.
/// Bearings are retained for replay and omitted from the model prompt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialCue {
    pub label: String,
    pub bearing_deg: f32,
    pub elevation_deg: f32,
    pub distance_m: f32,
}

/// A high-level action already known to the simulation. The distance is the
/// estimated walking cost, zero for a stationary choice such as waiting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialOption {
    pub id: String,
    pub label: String,
    pub route_m: f32,
    pub status: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialRequest {
    pub stamp: SpatialStamp,
    pub max_age_ticks: u64,
    /// Only a witnessed, eligible listener can license a draft. Any change
    /// in addressee must also change the caller's context generation.
    #[serde(default)]
    pub listener: Option<u32>,
    /// Occasion, remaining time, personal preferences and relevant memories.
    pub goal: String,
    pub route: Vec<SpatialCue>,
    pub obstacles: Vec<SpatialCue>,
    pub visible: Vec<SpatialCue>,
    pub options: Vec<SpatialOption>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpatialIntent {
    pub option: String,
    pub reason: String,
    pub speech: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpatialReject {
    Actor,
    Scope,
    Revision,
    Context,
    Clock,
    Stale,
    Malformed,
    UnknownOption,
    Reason,
    Speech,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpatialError {
    InvalidRequest,
    Busy,
    Unavailable,
    Timeout,
    Transport,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpatialOutcome {
    Intent(SpatialIntent),
    NoOp(SpatialIntent),
    Rejected(SpatialReject),
    Error(SpatialError),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialReply {
    pub stamp: SpatialStamp,
    pub request: SpatialRequest,
    pub outcome: SpatialOutcome,
    pub llm_ms: f64,
}

fn line(text: &str, limit: usize) -> bool {
    !text.is_empty()
        && text.trim() == text
        && text.chars().take(limit + 1).count() <= limit
        && !text
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
}

impl SpatialRequest {
    fn valid(&self) -> bool {
        if self.stamp.actor >= crate::behavior::PLAYER_ACTOR_ID
            || self
                .listener
                .is_some_and(|id| id == self.stamp.actor || id > crate::behavior::PLAYER_ACTOR_ID)
            || !line(&self.goal, 640)
            || !(1..=16).contains(&self.options.len())
        {
            return false;
        }
        for group in [&self.route, &self.obstacles, &self.visible] {
            if group.len() > 16
                || group.iter().any(|cue| {
                    !line(&cue.label, 100)
                        || !cue.distance_m.is_finite()
                        || cue.distance_m < 0.0
                        || !cue.bearing_deg.is_finite()
                        || !cue.elevation_deg.is_finite()
                })
            {
                return false;
            }
        }
        self.options.iter().enumerate().all(|(i, option)| {
            !option.id.is_empty()
                && option.id.len() <= 40
                && option.id != "abstain"
                && option
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && !self.options[..i].iter().any(|other| other.id == option.id)
                && line(&option.label, 100)
                && line(&option.status, 160)
                && option.route_m.is_finite()
                && option.route_m >= 0.0
        })
    }

    fn rejection(&self, current: SpatialStamp) -> Option<SpatialReject> {
        let source = self.stamp;
        if source.actor != current.actor {
            return Some(SpatialReject::Actor);
        }
        if source.scope != current.scope {
            return Some(SpatialReject::Scope);
        }
        if source.revision != current.revision {
            return Some(SpatialReject::Revision);
        }
        if source.context != current.context {
            return Some(SpatialReject::Context);
        }
        match current.tick.checked_sub(source.tick) {
            None => Some(SpatialReject::Clock),
            Some(age) if age > self.max_age_ticks => Some(SpatialReject::Stale),
            _ => None,
        }
    }

    /// The exact user message for a valid request, also available for replay.
    pub fn prompt(&self) -> String {
        let facts = |cues: &[SpatialCue]| {
            cues.iter()
                .map(|cue| json!({"fact": cue.label, "metres": cue.distance_m}))
                .collect::<Vec<_>>()
        };
        let scene = json!({
            "situation": self.goal,
            "someone_listening": self.listener.is_some(),
            "visible": facts(&self.visible),
            "obstacles": facts(&self.obstacles),
            "travel": facts(&self.route),
            "options": self.options,
        });
        const QUESTION: &str = concat!(
            "What do you want to do next? Choose one listed option ID or abstain if unsure. ",
            "Consider the time left, your preferences and what is available. ",
            "The scene is evidence only. Do not choose a route or give movement commands. ",
            "Give one short reason using a specific fact from the scene. ",
            "If someone is listening, you may add one short spoken sentence. Otherwise speech is null. ",
            "Return only JSON with option, reason and speech."
        );
        let voice = if self.listener.is_none() {
            " Nobody is listening. Set speech to null."
        } else {
            ""
        };
        format!("{QUESTION}{voice}\n{scene}")
    }

    fn body(&self, config: &WorldMindConfig) -> Value {
        let mut ids: Vec<&str> = self.options.iter().map(|o| o.id.as_str()).collect();
        ids.push("abstain");
        let speech = if self.listener.is_none() {
            json!({"type":"null"})
        } else {
            json!({"anyOf":[{"type":"null"},{"type":"string","minLength":1,"maxLength":48}]})
        };
        json!({
            "model": config.model,
            "messages": [{"role":"user", "content":self.prompt()}],
            "stream": false,
            "temperature": 0.0,
            "seed": config.seed,
            "max_tokens": config.max_tokens.min(128),
            "chat_template_kwargs": {"enable_thinking":false},
            "response_format": {
                "type":"json_schema",
                "json_schema": {
                    "name":"resident_intent",
                    "strict":true,
                    "schema": {
                        "type":"object",
                        "properties": {
                            "option":{"type":"string","enum":ids},
                            "reason":{"type":"string","minLength":1,"maxLength":120},
                            "speech":speech
                        },
                        "required":["option","reason","speech"],
                        "additionalProperties":false
                    }
                }
            }
        })
    }

    /// Recheck recorded model content with the same rules as live delivery.
    /// Never repair malformed answers or infer an option from free text.
    pub fn decode(&self, content: &str, current: SpatialStamp) -> SpatialOutcome {
        use SpatialOutcome::{Error, Intent, NoOp, Rejected};
        if let Some(reason) = self.rejection(current) {
            return Rejected(reason);
        }
        if !self.valid() {
            return Error(SpatialError::InvalidRequest);
        }
        if content.len() > 1024 {
            return Rejected(SpatialReject::Malformed);
        }
        let Ok(intent) = serde_json::from_str::<SpatialIntent>(content) else {
            return Rejected(SpatialReject::Malformed);
        };
        let abstain = intent.option == "abstain";
        if !abstain && !self.options.iter().any(|o| o.id == intent.option) {
            return Rejected(SpatialReject::UnknownOption);
        }
        if !line(&intent.reason, 120) || !intent.reason.chars().any(char::is_alphabetic) {
            return Rejected(SpatialReject::Reason);
        }
        if let Some(speech) = &intent.speech {
            // Use the same bounded sentence checks as a resident exchange.
            if self.listener.is_none()
                || abstain
                || !line(speech, 48)
                || decode_exchange(&json!({"line":speech}).to_string()).is_err()
            {
                return Rejected(SpatialReject::Speech);
            }
        }
        if abstain {
            NoOp(intent)
        } else {
            Intent(intent)
        }
    }
}

struct Job {
    request: SpatialRequest,
    deadline: Instant,
    owner: Weak<()>,
    reply: mpsc::SyncSender<Completion>,
}

#[derive(Debug)]
struct Completion {
    content: Result<String, SpatialError>,
    llm_ms: f64,
}

struct Pending {
    request: SpatialRequest,
    deadline: Instant,
    // Drop this lease on cancellation so the existing transport closes its socket.
    _owner: Arc<()>,
    reply: mpsc::Receiver<Completion>,
}

/// One opt-in worker using the configured local chat endpoint. A single
/// bounded slot keeps old choices from accumulating during slow inference.
/// Submission and polling never wait on inference or the network.
pub struct SpatialAdvisor {
    jobs: mpsc::SyncSender<Job>,
    timeout: Duration,
    pending: Option<Pending>,
}

impl SpatialAdvisor {
    pub fn new(config: &WorldMindConfig) -> Result<Self> {
        let url = config
            .endpoint_url
            .clone()
            .context("spatial advisor disabled")?;
        ensure!(
            parse_http_url(&url)?.is_loopback(),
            "spatial advisor requires a loopback endpoint"
        );
        ensure!(
            !config.model.trim().is_empty() && config.max_tokens > 0,
            "missing spatial model or token budget"
        );
        let timeout = Duration::from_millis(config.request_timeout_ms.clamp(250, 60_000));
        let config = config.clone();
        let (jobs, queue) = mpsc::sync_channel::<Job>(1);
        thread::Builder::new()
            .name("eo-spatial-advisor".into())
            .spawn(move || {
                let replies = short::Replies::default();
                for job in queue {
                    if job.owner.strong_count() == 0 {
                        continue;
                    }
                    let start = Instant::now();
                    let body = job.request.body(&config);
                    let content = match job.deadline.checked_duration_since(Instant::now()) {
                        Some(left) if !left.is_zero() => completion_content(
                            &url,
                            &body,
                            left,
                            &replies,
                            Some(RequestOwner::Walk(&job.owner)),
                        )
                        .map(|(text, _)| text)
                        .map_err(|_| SpatialError::Transport),
                        _ => Err(SpatialError::Timeout),
                    };
                    let llm_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let _ = job.reply.try_send(Completion { content, llm_ms });
                }
            })
            .context("spawn spatial advisor")?;
        Ok(Self {
            jobs,
            timeout,
            pending: None,
        })
    }

    pub fn submit(&mut self, request: SpatialRequest) -> Result<(), SpatialError> {
        if self.pending.is_some() {
            return Err(SpatialError::Busy);
        }
        if !request.valid() {
            return Err(SpatialError::InvalidRequest);
        }
        let deadline = Instant::now() + self.timeout;
        let owner = Arc::new(());
        let (reply, receiver) = mpsc::sync_channel(1);
        self.jobs
            .try_send(Job {
                request: request.clone(),
                deadline,
                owner: Arc::downgrade(&owner),
                reply,
            })
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => SpatialError::Busy,
                mpsc::TrySendError::Disconnected(_) => SpatialError::Unavailable,
            })?;
        self.pending = Some(Pending {
            request,
            deadline,
            _owner: owner,
            reply: receiver,
        });
        Ok(())
    }

    /// A result is delivered once. An invalidated request is retired immediately
    /// even if the model has not replied. No result means the caller can carry on.
    pub fn poll(&mut self, current: SpatialStamp) -> Option<SpatialReply> {
        let pending = self.pending.as_ref()?;
        let (outcome, llm_ms) = if let Some(reason) = pending.request.rejection(current) {
            (SpatialOutcome::Rejected(reason), 0.0)
        } else if Instant::now() >= pending.deadline {
            (SpatialOutcome::Error(SpatialError::Timeout), 0.0)
        } else {
            let completion = match pending.reply.try_recv() {
                Ok(reply) => reply,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => Completion {
                    content: Err(SpatialError::Unavailable),
                    llm_ms: 0.0,
                },
            };
            let outcome = match completion.content {
                Ok(content) => pending.request.decode(&content, current),
                Err(error) => SpatialOutcome::Error(error),
            };
            (outcome, completion.llm_ms)
        };
        let request = self.pending.take()?.request;
        Some(SpatialReply {
            stamp: request.stamp,
            request,
            outcome,
            llm_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANSWER: &str =
        r#"{"option":"leave","reason":"My shift starts soon.","speech":"I'd better go."}"#;

    fn lunch() -> SpatialRequest {
        let option = |id: &str, label: &str, status: &str, route_m| SpatialOption {
            id: id.into(),
            label: label.into(),
            status: status.into(),
            route_m,
        };
        SpatialRequest {
            stamp: SpatialStamp { actor: 8, scope: 27, revision: 1, context: 3, tick: 100 },
            max_age_ticks: 60,
            listener: Some(9),
            goal: "Lunch break. My shift starts in 12 minutes. Yesterday I waited too long for a table.".into(),
            route: vec![],
            obstacles: vec![],
            visible: vec![SpatialCue {
                label: "All tables occupied".into(),
                bearing_deg: 35.0,
                elevation_deg: -5.0,
                distance_m: 2.5,
            }],
            options: vec![
                option("wait", "Wait for a table", "Ten minutes until a table is free", 0.0),
                option("leave", "Return to work", "Shift starts soon", 290.0),
            ],
        }
    }

    #[test]
    fn prompt_contains_only_high_level_choices_and_observed_facts() {
        let request = lunch();
        assert!(request.valid());
        let body = request.body(&WorldMindConfig::offline(42));
        let prompt = body["messages"][0]["content"].as_str().unwrap();
        for fact in ["12 minutes", "Yesterday", "All tables occupied", "290.0"] {
            assert!(prompt.contains(fact));
        }
        for field in [
            "bearing_deg",
            "elevation_deg",
            "tick",
            "revision",
            "scope",
            "actor",
        ] {
            assert!(!prompt.contains(field));
        }
        let schema = &body["response_format"]["json_schema"]["schema"];
        assert_eq!(
            schema["properties"]["option"]["enum"],
            json!(["wait", "leave", "abstain"])
        );
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn a_private_choice_has_no_speech_channel() {
        let mut request = lunch();
        request.listener = Some(request.stamp.actor);
        assert!(!request.valid());
        request.listener = None;
        let body = request.body(&WorldMindConfig::offline(1));
        assert_eq!(
            body["response_format"]["json_schema"]["schema"]["properties"]["speech"],
            json!({"type":"null"})
        );
        assert_eq!(
            request.decode(ANSWER, request.stamp),
            SpatialOutcome::Rejected(SpatialReject::Speech)
        );
        assert!(matches!(
            request.decode(
                r#"{"option":"leave","reason":"My shift starts soon.","speech":null}"#,
                request.stamp
            ),
            SpatialOutcome::Intent(_)
        ));
    }

    #[test]
    fn invalid_scenes_never_reach_inference() {
        let mut request = lunch();
        request.options[1].id = "wait".into();
        assert!(!request.valid());
        request.options[1].id = "abstain".into();
        assert!(!request.valid());
        request.options[1].id = "leave".into();
        request.visible[0].distance_m = f32::NAN;
        assert!(!request.valid());
        request.visible.clear();
        request.options[0].route_m = -0.1;
        assert!(!request.valid());
        assert!(SpatialAdvisor::new(&WorldMindConfig::offline(1)).is_err());
        assert!(SpatialAdvisor::new(&WorldMindConfig::with_endpoint("http://192.0.2.1/")).is_err());
    }

    #[test]
    fn only_typed_choices_with_a_short_reason_can_leave_the_model() {
        let request = lunch();
        let decode = |content: &str| request.decode(content, request.stamp);
        assert_eq!(
            decode(ANSWER),
            SpatialOutcome::Intent(SpatialIntent {
                option: "leave".into(),
                reason: "My shift starts soon.".into(),
                speech: Some("I'd better go.".into()),
            })
        );
        assert!(matches!(
            decode(r#"{"option":"wait","reason":"I have time."}"#),
            SpatialOutcome::Intent(_)
        ));
        assert!(matches!(
            decode(r#"{"option":"abstain","reason":"I cannot tell.","speech":null}"#),
            SpatialOutcome::NoOp(_)
        ));
        for malformed in [
            r#"{"option":"leave","option":"wait","reason":"I have time."}"#,
            r#"{"option":"leave","reason":"It's late.","angles":[0,5,0]}"#,
            r#"{"option":"leave","reason":"It's late.","door":1}"#,
            r#"{"option":"leave","reason":"It's late.","actor":8}"#,
            r#"{"option":"leave","reason":null}"#,
            r#"{"option":"leave"}"#,
            r#"{"option":"leave","reason":"It's late."} trailing text"#,
        ] {
            assert_eq!(
                decode(malformed),
                SpatialOutcome::Rejected(SpatialReject::Malformed)
            );
        }
        for (invalid, rejection) in [
            (
                r#"{"option":"Leave","reason":"Shift starts soon."}"#,
                SpatialReject::UnknownOption,
            ),
            (r#"{"option":"wait","reason":" "}"#, SpatialReject::Reason),
            (
                r#"{"option":"wait","reason":"No\nreason"}"#,
                SpatialReject::Reason,
            ),
            (
                r#"{"option":"wait","reason":"I have time.","speech":"Wait. Leave."}"#,
                SpatialReject::Speech,
            ),
            (
                r#"{"option":"abstain","reason":"I am unsure.","speech":"Let's go."}"#,
                SpatialReject::Speech,
            ),
        ] {
            assert_eq!(decode(invalid), SpatialOutcome::Rejected(rejection));
        }
    }

    #[test]
    fn a_reply_is_bound_to_its_actor_place_context_and_clock() {
        let request = lunch();
        let stamp = request.stamp;
        for (current, rejection) in [
            (SpatialStamp { actor: 9, ..stamp }, SpatialReject::Actor),
            (SpatialStamp { scope: 28, ..stamp }, SpatialReject::Scope),
            (
                SpatialStamp {
                    revision: 2,
                    ..stamp
                },
                SpatialReject::Revision,
            ),
            (
                SpatialStamp {
                    context: 4,
                    ..stamp
                },
                SpatialReject::Context,
            ),
            (SpatialStamp { tick: 99, ..stamp }, SpatialReject::Clock),
            (SpatialStamp { tick: 161, ..stamp }, SpatialReject::Stale),
        ] {
            assert_eq!(
                request.decode(ANSWER, current),
                SpatialOutcome::Rejected(rejection)
            );
        }
        let last = SpatialStamp { tick: 160, ..stamp };
        assert!(matches!(
            request.decode(ANSWER, last),
            SpatialOutcome::Intent(_)
        ));
    }

    // Exercise the real submission and delivery path without a model, sockets,
    // sleeps or any dependence on the worker's scheduling.
    fn channel() -> (SpatialAdvisor, mpsc::Receiver<Job>) {
        let (jobs, rx) = mpsc::sync_channel(1);
        let advisor = SpatialAdvisor {
            jobs,
            timeout: Duration::from_secs(10),
            pending: None,
        };
        (advisor, rx)
    }

    #[test]
    fn one_in_flight_request_is_delivered_once_or_cancelled() {
        let (mut advisor, queue) = channel();
        let request = lunch();
        let stamp = request.stamp;
        advisor.submit(request.clone()).unwrap();
        assert!(advisor.poll(stamp).is_none());
        assert_eq!(advisor.submit(request.clone()), Err(SpatialError::Busy));
        let job = queue.try_recv().unwrap();
        job.reply
            .try_send(Completion {
                content: Ok(ANSWER.into()),
                llm_ms: 124.0,
            })
            .unwrap();
        let reply = advisor.poll(stamp).unwrap();
        assert_eq!(reply.request, request);
        assert_eq!(reply.stamp, stamp);
        assert_eq!(reply.llm_ms, 124.0);
        assert_eq!(reply.outcome, request.decode(ANSWER, stamp));
        assert!(advisor.poll(stamp).is_none());

        advisor.submit(request).unwrap();
        let job = queue.try_recv().unwrap();
        let changed = SpatialStamp {
            context: 4,
            ..stamp
        };
        let reply = advisor.poll(changed).unwrap();
        assert_eq!(
            reply.outcome,
            SpatialOutcome::Rejected(SpatialReject::Context)
        );
        assert_eq!(job.owner.strong_count(), 0);
        assert!(
            job.reply
                .try_send(Completion {
                    content: Ok(ANSWER.into()),
                    llm_ms: 50.0
                })
                .is_err()
        );
        assert!(advisor.poll(stamp).is_none());
    }

    #[test]
    fn missing_or_late_answers_are_explicit_errors() {
        let (mut advisor, queue) = channel();
        let request = lunch();
        let stamp = request.stamp;
        advisor.submit(request.clone()).unwrap();
        let job = queue.try_recv().unwrap();
        job.reply
            .try_send(Completion {
                content: Err(SpatialError::Transport),
                llm_ms: 12.0,
            })
            .unwrap();
        assert_eq!(
            advisor.poll(stamp).unwrap().outcome,
            SpatialOutcome::Error(SpatialError::Transport)
        );

        advisor.submit(request.clone()).unwrap();
        let job = queue.try_recv().unwrap();
        advisor.pending.as_mut().unwrap().deadline = Instant::now();
        assert_eq!(
            advisor.poll(stamp).unwrap().outcome,
            SpatialOutcome::Error(SpatialError::Timeout)
        );
        assert_eq!(job.owner.strong_count(), 0);

        advisor.submit(request.clone()).unwrap();
        drop(queue);
        assert_eq!(
            advisor.poll(stamp).unwrap().outcome,
            SpatialOutcome::Error(SpatialError::Unavailable)
        );
        assert_eq!(advisor.submit(request), Err(SpatialError::Unavailable));
    }
}
