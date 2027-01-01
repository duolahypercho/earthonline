//! Read the task service's bounded, atomic projection. The game never opens
//! SQLite or waits for a filesystem or agent.
use super::*;
use eo_ui::photo::PhotoRow;
use std::path::Path;

#[derive(Default)]
pub(super) struct Work {
    next: Option<Instant>,
    pending: Option<mpsc::Receiver<Result<Value>>>,
    snapshot: Value,
    error: Option<String>,
}

fn load(path: &Path) -> Result<Value> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(2_000_001)
        .read_to_end(&mut data)?;
    ensure!(data.len() <= 2_000_000, "Task snapshot is too large");
    let value: Value = serde_json::from_slice(&data)?;
    ensure!(
        value["version"] == 1 && value["tasks"].is_array() && value["activity"].is_array(),
        "Unsupported task snapshot"
    );
    Ok(value)
}

fn stale(snapshot: &Value, now: f64) -> bool {
    snapshot["time"]
        .as_f64()
        .is_none_or(|t| !(0.0..=15.).contains(&(now - t)))
}

/// The MCP adapter's task identity is exactly "mcp-" plus the scene
/// session ID. Never guess an identity from a path or an actor prefix.
pub(super) fn label(actor: &str) -> String {
    let id = actor.strip_prefix("mcp-").unwrap_or(actor);
    if id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit()) {
        format!("mcp-{}", &id[..8])
    } else {
        actor.to_owned()
    }
}

fn timestamp(row: &Value) -> String {
    let Some(stamp) = row["stamp"].as_f64().filter(|t| t.is_finite() && *t >= 0.) else {
        return String::new();
    };
    let t = stamp as u64 % 86_400;
    format!("{:02}:{:02}:{:02} UTC · ", t / 3600, t / 60 % 60, t % 60)
}

impl Work {
    pub(super) fn warning(&self) -> Option<String> {
        let now = SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default().as_secs_f64();
        if let Some(e) = &self.error {
            Some(format!("Task feed unavailable · {e}"))
        } else if self.snapshot.is_null() {
            Some("Waiting for task feed".into())
        } else {
            stale(&self.snapshot, now).then(|| "Task feed stale · showing saved activity".into())
        }
    }

    pub(super) fn latest_seq(&self) -> u64 {
        self.snapshot["tasks"].as_array().into_iter().flatten()
            .filter_map(|row| row["seq"].as_u64()).max().unwrap_or(0)
    }

    pub(super) fn assignments(&self, actor: &str) -> String {
        let now = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        if self.error.is_some() || stale(&self.snapshot, now) {
            return "Assignments unavailable".into();
        }
        let worker = format!("mcp-{actor}");
        let current: Vec<_> = self.snapshot["tasks"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|row| row["actor"] == worker && row["state"] == "active")
            .filter_map(|row| row["id"].as_str())
            .take(8)
            .collect();
        if current.is_empty() {
            "No matching active claim in snapshot".into()
        } else {
            format!("Current tasks · {}", current.join(" · "))
        }
    }

    pub(super) fn update(&mut self, dir: &Path) {
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(Ok(snapshot)) => {
                    self.snapshot = snapshot;
                    self.error = None;
                }
                Ok(Err(e)) => self.error = Some(e.to_string()),
                Err(mpsc::TryRecvError::Empty) => return,
                Err(_) => self.error = Some("Task reader stopped".into()),
            }
            self.pending = None;
        }
        if self.next.is_some_and(|t| Instant::now() < t) {
            return;
        }
        self.next = Some(Instant::now() + std::time::Duration::from_secs(2));
        let path = dir.join("editor-work.json");
        let (tx, rx) = mpsc::sync_channel(1);
        self.pending = Some(rx);
        let _ = std::thread::Builder::new()
            .name("editor-work".into())
            .spawn(move || {
                let _ = tx.send(load(&path));
            });
    }

    pub(super) fn rows(&self, events: bool) -> Vec<PhotoRow> {
        let now = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let mut out = Vec::new();
        if self.error.is_some() || stale(&self.snapshot, now) {
            let state = if self.snapshot.is_null() {
                "Offline"
            } else {
                "Stale"
            };
            out.push(
                PhotoRow::new("Task service", state.into(), None)
                    .note("Start tools/one_engine.sh tasks serve. Older rows are a snapshot."),
            );
        }
        let key = if events { "activity" } else { "tasks" };
        let Some(rows) = self.snapshot[key].as_array() else {
            return out;
        };
        if !events {
            let count = |k: &str| rows.iter().filter(|r| r["state"] == k).count();
            out.push(
                PhotoRow::new("In progress", format!("{} active", count("active")), None).note(
                    &format!(
                        "{} in review · {} blocked · showing {} of {}",
                        count("review"),
                        count("blocked"),
                        rows.len(),
                        self.snapshot["total"]
                    ),
                ),
            );
        }
        for row in rows {
            let field = |k: &str| row[k].as_str().unwrap_or("—");
            if events {
                out.push(
                    PhotoRow::new(
                        &format!("#{}  {}", row["seq"], field("task")),
                        field("action").into(),
                        None,
                    )
                    .note(&format!(
                        "{}{} · {}",
                        timestamp(row),
                        label(field("actor")),
                        field("note")
                    )),
                );
            } else {
                let detail = match (row["count"].as_u64(), row["files"][0].as_str()) {
                    (Some(n), Some(file)) => format!("{n} files · {file}"),
                    _ => field("note").to_owned(),
                };
                out.push(
                    PhotoRow::new(
                        &format!("{}  {}", field("id"), match row["actor"].as_str() {
                            Some(actor) if !actor.is_empty() => label(actor),
                            _ => "Unassigned".into(),
                        }),
                        field("state").into(),
                        None,
                    )
                    .note(&format!("{}{} · {detail}", timestamp(row), field("title"))),
                );
            }
        }
        if out.is_empty() {
            out.push(PhotoRow::new("No activity", String::new(), None));
        }
        out
    }
}

#[test]
fn engine_dock_matches_only_the_exact_mcp_session() {
    let actor = "11223344556677889900aabbccddeeff";
    let other = "11223344556677889900aabbccddeef0";
    let now = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let mut work = Work::default();
    work.snapshot = json!({"time":now, "tasks":[
        {"state":"active", "actor":format!("mcp-{actor}"), "id":"LIVE"},
        {"state":"accepted", "actor":format!("mcp-{actor}"), "id":"OLD"},
        {"state":"active", "actor":format!("mcp-{other}"), "id":"OTHER"}
    ]});
    assert_eq!(work.assignments(actor), "Current tasks · LIVE");
    assert_eq!(work.assignments(other), "Current tasks · OTHER");
    assert_eq!(label(actor), label(&format!("mcp-{actor}")));
    work.snapshot["time"] = json!(0);
    assert_eq!(work.assignments(actor), "Assignments unavailable");
}

#[test]
fn engine_dock_does_not_report_stale_work_as_live() {
    assert!(stale(&Value::Null, 50.));
    assert!(!stale(&json!({"time": 42}), 50.));
    assert!(stale(&json!({"time": 20}), 50.));
    let work = Work {
        snapshot: json!({"version":1,"time":0,"total":1,
        "tasks":[{"id":"E","state":"active","actor":"Ada","title":"Door","files":["panel.rs"],"count":1}],
        "activity":[{"seq":10,"actor":"Ben","task":"E","action":"reject","note":"stale frame"}]}),
        ..Default::default()
    };
    assert!(work.warning().unwrap().contains("stale"));
    assert_eq!(timestamp(&json!({"stamp":90_061.5})), "01:01:01 UTC · ");
    assert_eq!(work.rows(false)[0].value, "Stale");
    assert!(
        work.rows(false)[2]
            .note
            .as_ref()
            .unwrap()
            .contains("panel.rs")
    );
    assert!(work.rows(true)[1].note.as_ref().unwrap().contains("Ben"));
}
