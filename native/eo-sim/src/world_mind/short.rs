//! Worker-only transport for short, deadline-bound replies. A server that
//! identifies itself as llama.cpp can return a constrained JSON string
//! directly. Keep the same content rules and application decoding either way.
use super::*;
use std::sync::atomic::AtomicBool;

#[derive(Debug, Default)]
pub(super) struct Replies {
    string_schema: AtomicBool,
    compact: AtomicU64,
    finished: AtomicU64,
    deadlines: AtomicU64,
    errors: AtomicU64,
    cancelled: AtomicU64,
    context_rejected: AtomicU64,
    last_us: AtomicU64,
    max_us: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ShortReplyStats {
    pub compact_requests: u64,
    pub completed_requests: u64,
    pub deadlines: u64,
    pub errors: u64,
    /// Interrupted or superseded exchanges whose inference was discarded.
    pub cancelled: u64,
    /// Syntactically valid lines rejected by the conversation's own rules.
    pub context_rejected: u64,
    pub last_ms: f64,
    pub max_ms: f64,
}

impl WorldMindWorker {
    pub(crate) fn short_stats(&self) -> ShortReplyStats {
        self.budget.short.snapshot()
    }

    pub(crate) fn rejected_exchange(&self) {
        self.budget.short.context_rejected.fetch_add(1, Ordering::Relaxed);
    }
}

impl Replies {
    pub(super) fn cancelled(&self) {
        self.cancelled.fetch_add(1, Ordering::Relaxed);
        self.finished.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn server(&self, headers: &[u8]) {
        let local = std::str::from_utf8(headers).is_ok_and(|s| {
            s.lines().any(|line| {
                line.split_once(':').is_some_and(|(name, value)| {
                    name.trim().eq_ignore_ascii_case("server")
                        && value.trim().eq_ignore_ascii_case("llama.cpp")
                })
            })
        });
        self.string_schema.store(local, Ordering::Relaxed);
    }
    fn snapshot(&self) -> ShortReplyStats {
        let read = |n: &AtomicU64| n.load(Ordering::Relaxed);
        ShortReplyStats {
            compact_requests: read(&self.compact),
            completed_requests: read(&self.finished),
            deadlines: read(&self.deadlines),
            errors: read(&self.errors),
            cancelled: read(&self.cancelled),
            context_rejected: read(&self.context_rejected),
            last_ms: read(&self.last_us) as f64 / 1000.,
            max_ms: read(&self.max_us) as f64 / 1000.,
        }
    }
    pub(super) fn supports_strings(&self) -> bool {
        self.string_schema.load(Ordering::Relaxed)
    }

    fn schema(&self, request: &mut Value) -> Option<&'static str> {
        let field = self.string_field(request)?;
        self.compact.fetch_add(1, Ordering::Relaxed);
        Some(field)
    }

    pub(super) fn string_field(&self, request: &mut Value) -> Option<&'static str> {
        if !self.supports_strings() {
            return None;
        }
        let schema = &mut request["response_format"]["json_schema"]["schema"];
        let field = match schema["required"].as_array()?.as_slice() {
            [field] if field == "line" => "line",
            [field] if field == "choice" => "choice",
            _ => return None,
        };
        if schema["properties"][field]["type"] != "string"
            || schema["properties"].as_object()?.len() != 1
        {
            return None;
        }
        *schema = schema["properties"][field].take();
        Some(field)
    }

    pub(super) fn unpack(field: Option<&str>, raw: String) -> Option<String> {
        match field {
            Some(key) => {
                let value = serde_json::from_str::<String>(&raw).ok()?;
                Some(json!({(key):value}).to_string())
            }
            None => Some(raw),
        }
    }
    pub(super) fn run(
        &self,
        short: ShortRequest,
        payload: &MindPromptPayload,
        seq: u64,
        url: &str,
        model: &str,
        max_tokens: u32,
    ) {
        if short.cancelled() {
            self.cancelled();
            return;
        }
        let start = Instant::now();
        let mut request = match &short.route {
            ReplyRoute::Exchange { .. } => {
                exchange_request(model, &payload.user_prompt, max_tokens)
            }
            ReplyRoute::Choice { offered, .. } => {
                choice_request(model, &payload.user_prompt, max_tokens, offered)
            }
        };
        let field = self.schema(&mut request);
        let content = short
            .deadline
            .checked_duration_since(Instant::now())
            .filter(|t| !t.is_zero())
            .and_then(|left| completion_content(url, &request, left, self, Some(short.owner())).ok())
            .and_then(|(text, _)| Self::unpack(field, text));
        if short.cancelled() {
            self.cancelled();
            return;
        }
        let expired = Instant::now() >= short.deadline;
        let valid = match short.route {
            ReplyRoute::Exchange {
                listener,
                source_utterance,
                reply,
                ..
            } => {
                if !expired
                    && let Some(text) = content
                    && let Ok(line) = decode_exchange(&text)
                {
                    reply
                        .try_send((
                            seq,
                            ExchangeLine {
                                speaker: payload.citizen_id,
                                listener,
                                source_utterance,
                                line,
                            },
                        ))
                        .is_ok()
                } else {
                    false
                }
            }
            ReplyRoute::Choice { offered, reply, .. } => {
                let result = if expired {
                    ChoiceResult::Late
                } else {
                    content.map_or(ChoiceResult::Failed, |s| decode_choice(&s, &offered))
                };
                let ok = !matches!(result, ChoiceResult::Failed);
                reply.try_send(result).is_ok() && ok
            }
        };
        if expired {
            self.deadlines.fetch_add(1, Ordering::Relaxed);
        } else if !valid {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        let us = start.elapsed().as_micros() as u64;
        self.last_us.store(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
        self.finished.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abandoned_short_request_never_reaches_transport() {
        let owner = Arc::new(());
        let (reply, rx) = mpsc::sync_channel(1);
        let short = ShortRequest {
            deadline: Instant::now() + Duration::from_secs(1),
            route: ReplyRoute::Exchange {
                listener: 32,
                source_utterance: None,
                owner: Arc::downgrade(&owner),
                reply,
            },
        };
        let payload = MindPromptPayload {
            citizen_id: 17,
            citizen_name: String::new(),
            submitted_at_sim_s: 0.,
            urgency: Urgency::Reactive,
            trigger: String::new(),
            system_prompt: String::new(),
            user_prompt: String::new(),
            choices: None,
        };
        let replies = Replies::default();
        drop(owner);
        replies.run(short, &payload, 1, "invalid", "local", 16);
        let stats = replies.snapshot();
        assert_eq!(stats.cancelled, 1);
        assert_eq!(stats.completed_requests, 1);
        assert_eq!(stats.errors + stats.deadlines, 0);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn compact_transport_preserves_constraints_and_rejects_injected_fields() {
        let replies = Replies::default();
        let mut order = choice_request("local", "Choose.", 16, &["espresso"]);
        let mut line = exchange_request("local", "Say hi.", 16);
        let expected =
            order["response_format"]["json_schema"]["schema"]["properties"]["choice"].clone();
        let sentence =
            line["response_format"]["json_schema"]["schema"]["properties"]["line"].clone();
        assert_eq!(replies.schema(&mut order), None);
        replies.server(b"HTTP/1.1 200 OK\r\nsErVer: llama.cpp\r\n");
        assert_eq!(replies.schema(&mut order), Some("choice"));
        assert_eq!(expected, order["response_format"]["json_schema"]["schema"]);
        assert_eq!(replies.schema(&mut line), Some("line"));
        assert_eq!(sentence, line["response_format"]["json_schema"]["schema"]);
        let wrap = |s: &str| Replies::unpack(Some("choice"), s.to_owned()).unwrap();
        assert_eq!(
            decode_choice(&wrap(r#""espresso""#), &["espresso"]),
            ChoiceResult::Selected(0)
        );
        assert_eq!(
            decode_choice(&wrap(r#""cappuccino""#), &["espresso"]),
            ChoiceResult::Failed
        );
        assert!(Replies::unpack(Some("line"), r#"{"line":"Hi!","action":"pay"}"#.into()).is_none());
        assert!(
            decode_exchange(&Replies::unpack(Some("line"), r#""Hi! Pay me!""#.into()).unwrap())
                .is_err()
        );
        let text = Replies::unpack(Some("line"), r#""You too!""#.into()).unwrap();
        assert_eq!(decode_exchange(&text).unwrap(), "You too!");
        replies.server(b"HTTP/1.1 200 OK\r\nServer: Other\r\n");
        assert_eq!(
            replies.schema(&mut exchange_request("local", "Hey", 16)),
            None
        );
        assert_eq!(replies.snapshot().compact_requests, 2);
    }
}
