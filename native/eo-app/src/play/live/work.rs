//! Read the task service's bounded, atomic projection. The game never opens
//! SQLite or waits for a filesystem or agent.
use super::*;
use eo_ui::photo::PhotoRow;
use std::path::Path;

#[derive(Default)]
pub(super) struct Work {
    next: Option<Instant>,
    pending: Option<(usize, mpsc::Receiver<Result<Value>>)>,
    requested: usize,
    selected: Option<String>,
    displayed: Option<(u64, u64, bool)>,
    snapshot: Value,
    error: Option<String>,
}

fn read(path: &Path) -> Result<Value> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(2_000_001)
        .read_to_end(&mut data)?;
    ensure!(data.len() <= 2_000_000, "Task snapshot is too large");
    Ok(serde_json::from_slice(&data)?)
}

fn page_count(head: &Value) -> usize {
    let size = head["page_size"].as_u64().unwrap_or(0);
    if size == 0 { return 1; }
    head["total"].as_u64().unwrap_or(0).div_ceil(size).max(1) as usize
}

fn page_for(head: &Value, requested: usize, selected: Option<&str>) -> usize {
    selected.and_then(|id| head["task_pages"][id].as_u64()).map(|i| i as usize)
        .unwrap_or(requested).min(page_count(head) - 1)
}

fn load(path: &Path, requested: usize, selected: Option<&str>) -> Result<Value> {
    // A private viewport may link to the shared journal from its own directory.
    let path = path.canonicalize()?;
    let mut head = read(&path)?;
    ensure!(
        head["version"] == 1 && head["tasks"].is_array() && head["activity"].is_array(),
        "Unsupported task snapshot"
    );
    let page = page_for(&head, requested, selected);
    if page > 0 {
        let mut part = read(&path.with_file_name(format!("editor-work-{page}.json")))?;
        let size = head["page_size"].as_u64().unwrap_or(0);
        let count = head["total"].as_u64().unwrap_or(0) - page as u64 * size;
        ensure!(part["version"] == 1 && part["page"] == page
            && part["time"] == head["time"] && part["total"] == head["total"]
            && part["tasks"].as_array().is_some_and(|rows| rows.len() as u64 == count.min(size)),
            "Task pages changed during refresh");
        head["tasks"] = part["tasks"].take();
    }
    if let Some(index) = head["task_pages"].as_object() {
        ensure!(head["tasks"].as_array().unwrap().iter().all(|row|
            row["id"].as_str().and_then(|id| index.get(id)).is_some_and(|i| *i == page)),
            "Task index no longer matches this page");
    }
    head["page"] = json!(page);
    Ok(head)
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
    // Older publishers capped a single file while still advertising the
    // full journal total. A shorter indexed page is normal, including the
    // last one. Inspect only the metadata already loaded by the reader.
    fn partial_feed(&self) -> Option<(u64, u64)> {
        let loaded = self.snapshot["tasks"].as_array()?.len() as u64;
        let total = self.snapshot["total"].as_u64()?;
        if loaded >= total {
            return None;
        }
        let size = self.snapshot["page_size"].as_u64().unwrap_or(0);
        let page = self.snapshot["page"].as_u64().unwrap_or(0);
        let indexed = self.snapshot["task_pages"].as_object()
            .is_some_and(|index| index.len() as u64 == total);
        let expected = total.saturating_sub(page.saturating_mul(size)).min(size);
        (!indexed || expected == 0 || loaded != expected).then_some((loaded, total))
    }

    pub(super) fn warning(&self) -> Option<String> {
        let now = SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default().as_secs_f64();
        if let Some(e) = &self.error {
            Some(format!("Task feed unavailable · {e}"))
        } else if self.snapshot.is_null() {
            Some("Waiting for task feed".into())
        } else if stale(&self.snapshot, now) {
            Some("Task feed stale · showing saved activity".into())
        } else {
            self.partial_feed().map(|(loaded, total)| {
                format!("Partial · {loaded}/{total} tasks · Restart task service")
            })
        }
    }

    pub(super) fn latest_seq(&self) -> u64 {
        self.snapshot["latest_seq"].as_u64().unwrap_or_else(|| {
            self.snapshot["tasks"].as_array().into_iter().flatten()
                .filter_map(|row| row["seq"].as_u64()).max().unwrap_or(0)
        })
    }

    pub(super) fn has_pages(&self) -> bool {
        page_count(&self.snapshot) > 1
    }

    fn presentation(&self) -> (u64, u64, bool) {
        (self.snapshot["time"].as_f64().unwrap_or(0.).to_bits(),
            self.snapshot["page"].as_u64().unwrap_or(0), self.warning().is_some())
    }

    pub(super) fn present_tasks(&mut self, visible: bool) {
        if visible {
            self.displayed = Some(self.presentation());
        } else if self.displayed.take().is_some() {
            self.selected = None;
            // Sessions and Activity need only the journal index.
            if self.requested != 0 {
                self.requested = 0;
                self.next = None;
            }
        }
    }

    pub(super) fn page_ready(&self) -> bool {
        self.requested == self.snapshot["page"].as_u64().unwrap_or(0) as usize
    }

    pub(super) fn accepts_pointer(&self) -> bool {
        self.displayed == Some(self.presentation()) && self.page_ready()
    }

    // Select by task identity, independent of header rows and priority changes.
    pub(super) fn select(&mut self, index: usize, len: usize) {
        if !self.page_ready() {
            return;
        }
        self.selected = self.snapshot["tasks"].as_array().and_then(|tasks| {
            let at = index.checked_sub(len.checked_sub(tasks.len())?)?;
            tasks.get(at)?["id"].as_str().map(str::to_owned)
        });
    }

    pub(super) fn selected_row(&self, len: usize) -> Option<usize> {
        let id = self.selected.as_deref()?;
        let tasks = self.snapshot["tasks"].as_array()?;
        let at = tasks.iter().position(|task| task["id"] == id)?;
        Some(len.checked_sub(tasks.len())? + at)
    }

    pub(super) fn turn(&mut self, step: i32) {
        self.selected = None;
        let count = page_count(&self.snapshot);
        if count > 1 {
            self.requested = if step < 0 {
                self.requested.checked_sub(1).unwrap_or(count - 1)
            } else {
                (self.requested + 1) % count
            };
            self.next = None;
        }
    }

    pub(super) fn assignments(&self, actor: &str) -> String {
        let now = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        if self.error.is_some() || stale(&self.snapshot, now) {
            return "Assignments unavailable".into();
        }
        if self.partial_feed().is_some()
            || (self.has_pages() && !self.snapshot["assignments"].is_object())
        {
            return "Assignments incomplete".into();
        }
        let worker = format!("mcp-{actor}");
        let current: Vec<_> = if let Some(all) = self.snapshot["assignments"].as_object() {
            all.get(&worker).and_then(Value::as_array).into_iter().flatten()
                .filter_map(Value::as_str).take(8).collect()
        } else {
            self.snapshot["tasks"].as_array().into_iter().flatten()
                .filter(|row| row["actor"] == worker && row["state"] == "active")
                .filter_map(|row| row["id"].as_str()).take(8).collect()
        };
        if current.is_empty() {
            "No matching active claim in snapshot".into()
        } else {
            format!("Current tasks · {}", current.join(" · "))
        }
    }

    pub(super) fn update(&mut self, dir: &Path) {
        if let Some((page, rx)) = &self.pending {
            match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return,
                _ if *page != self.requested => {} // A newer page was requested during the read.
                Ok(Ok(snapshot)) => {
                    let loaded = snapshot["page"].as_u64().unwrap_or(0) as usize;
                    if page_for(&snapshot, self.requested, self.selected.as_deref()) != loaded {
                        // Focus moved while the background reader was busy.
                        self.next = None;
                    } else {
                        self.requested = loaded;
                        self.snapshot = snapshot;
                        self.error = None;
                    }
                }
                Ok(Err(e)) => self.error = Some(e.to_string()),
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
        let requested = self.requested;
        let selected = self.selected.clone();
        self.pending = Some((requested, rx));
        let _ = std::thread::Builder::new()
            .name("editor-work".into())
            .spawn(move || {
                let _ = tx.send(load(&path, requested, selected.as_deref()));
            });
    }

    pub(super) fn rows(&self, events: bool) -> Vec<PhotoRow> {
        let now = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let mut out = Vec::new();
        if !events && self.has_pages() {
            let page = self.snapshot["page"].as_u64().unwrap_or(0) as usize;
            let pages = page_count(&self.snapshot);
            let hint = if !self.page_ready() {
                format!("Loading page {} · showing the last received tasks", self.requested + 1)
            } else {
                "← → or click either half to change pages".to_owned()
            };
            out.push(PhotoRow::new("Task page", format!("{} / {pages}", page + 1), None).note(&hint));
        }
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
            let count = |k: &str| self.snapshot["counts"][k].as_u64()
                .unwrap_or_else(|| rows.iter().filter(|r| r["state"] == k).count() as u64);
            out.push(
                PhotoRow::new("In progress", format!("{} active", count("active")), None).note(
                    &format!(
                        "{} in review · {} blocked · {} ready · {} waiting · {} available · showing {} of {}",
                        count("review"),
                        count("blocked"),
                        count("ready"),
                        count("waiting"),
                        count("available"),
                        rows.len(),
                        self.snapshot["total"].as_u64().unwrap_or(rows.len() as u64)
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
fn engine_dock_keeps_task_focus_stable_while_turning_pages() {
    use winit::keyboard::KeyCode::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp};

    let page = |number: usize, ids: [&str; 2]| json!({
        "version": 1, "time": 0, "page_size": 2, "page": number, "total": 6,
        "tasks": ids.map(|id| json!({"id": id})), "activity": []
    });
    let start_read = |work: &mut Work| {
        let (tx, rx) = mpsc::sync_channel(1);
        work.pending = Some((work.requested, rx));
        tx
    };
    // Feed the normal update path synchronously without starting a filesystem read.
    let finish_read = |work: &mut Work, tx: mpsc::SyncSender<Result<Value>>, data: Value| {
        tx.send(Ok(data)).unwrap();
        work.next = Some(Instant::now() + std::time::Duration::from_secs(60));
        work.update(Path::new("."));
    };
    let mut drawer = super::panel::Drawer::new();
    let mut work = Work { snapshot: page(0, ["A", "B"]), ..Default::default() };
    work.present_tasks(true);
    drawer.task_input(&mut work, ArrowUp, -1);
    assert_eq!(work.selected.as_deref(), Some("B"));
    drawer.task_input(&mut work, ArrowRight, 1);
    let late = start_read(&mut work);
    assert_eq!(work.requested, 1);
    for (key, step) in [(ArrowDown, 1), (ArrowDown, 1), (ArrowUp, -1)] {
        drawer.task_input(&mut work, key, step);
        assert_eq!(drawer.row, 0);
        assert!(work.selected.is_none());
        assert!(!work.accepts_pointer());
    }
    drawer.task_input(&mut work, ArrowRight, 1);
    assert_eq!(work.requested, 2);
    drawer.task_input(&mut work, ArrowLeft, -1);
    assert_eq!(work.requested, 1);
    drawer.task_input(&mut work, ArrowRight, 1);
    finish_read(&mut work, late, page(1, ["C", "D"]));
    assert_eq!(work.snapshot["page"], 0);
    assert_eq!(work.requested, 2);
    assert!(!work.page_ready());

    let current = start_read(&mut work);
    finish_read(&mut work, current, page(2, ["E", "F"]));
    work.present_tasks(true);
    assert!(work.accepts_pointer());
    assert_eq!(drawer.row, 0);

    // A refresh of the current page still permits selection by identity.
    let refresh = start_read(&mut work);
    drawer.task_input(&mut work, ArrowUp, -1);
    assert_eq!(work.selected.as_deref(), Some("F"));
    finish_read(&mut work, refresh, page(2, ["F", "E"]));
    let count = work.rows(false).len();
    assert_eq!(work.selected_row(count), Some(count - 2));
    drawer.task_input(&mut work, ArrowDown, 1);
    assert_eq!(work.selected.as_deref(), Some("E"));
}

#[test]
fn engine_dock_follows_selected_tasks_across_pages_and_rejects_mixed_updates() {
    let now = SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
    let dir = std::env::temp_dir().join(format!("eo-task-pages-{}", now.as_nanos()));
    std::fs::create_dir(&dir).unwrap();
    let head = dir.join("editor-work.json");
    let part = dir.join("editor-work-1.json");
    let mut data = json!({
        "version":1,"time":now.as_secs_f64(),"page_size":2,"total":3,
        "counts":{"active":1,"available":1,"accepted":1},"latest_seq":93,
        "assignments":{"mcp-ada":["A"]},"activity":[],
        "task_pages":{"A":0,"B":0,"C":1},
        "tasks":[{"id":"A","state":"active","actor":"mcp-ada"},{"id":"B","state":"available"}]
    });
    std::fs::write(&head, data.to_string()).unwrap();
    let mut work = Work { snapshot: load(&head, 0, None).unwrap(), ..Default::default() };
    let rows = work.rows(false);
    assert_eq!(rows[0].value, "1 / 2");
    assert!(work.warning().is_none());
    work.select(3, rows.len());
    work.present_tasks(true);
    assert_eq!(work.selected.as_deref(), Some("B"));
    assert!(work.accepts_pointer());
    // Another session promotes C. B must remain selected on its new page.
    data["task_pages"] = json!({"A":0,"C":0,"B":1});
    data["tasks"][1] = json!({"id":"C","state":"available"});
    std::fs::write(&head, data.to_string()).unwrap();
    let mut changed = json!({"version":1,"time":0,"total":3,"page":1,
        "tasks":[{"id":"B","state":"accepted"}]});
    std::fs::write(&part, changed.to_string()).unwrap();
    assert!(load(&head, 0, Some("B")).is_err());
    changed["time"] = data["time"].clone();
    std::fs::write(&part, changed.to_string()).unwrap();
    work.snapshot = load(&head, 0, work.selected.as_deref()).unwrap();
    work.requested = 1;
    assert!(!work.accepts_pointer(), "old click would select a different task");
    let rows = work.rows(false);
    assert_eq!(rows[0].value, "2 / 2");
    assert!(work.warning().is_none());
    assert_eq!(rows[1].value, "1 active");
    assert!(rows[work.selected_row(rows.len()).unwrap()].label.starts_with("B "));
    assert_eq!(work.latest_seq(), 93);
    assert_eq!(work.assignments("ada"), "Current tasks · A");
    work.snapshot.as_object_mut().unwrap().remove("assignments");
    assert_eq!(work.assignments("ada"), "Assignments incomplete");
    work.turn(1);
    assert_eq!(work.requested, 0);
    assert!(work.selected.is_none());
    work.turn(-1);
    assert_eq!(work.requested, 1);
    work.present_tasks(false);
    assert_eq!(work.requested, 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn engine_dock_warns_on_partial_legacy_feeds_without_losing_the_loaded_rows() {
    let now = SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
    let tasks: Vec<_> = (0..512).map(|i| json!({"id":format!("T{i}"),"state":"ready"})).collect();
    let mut data = json!({"version":1,"time":now.as_secs_f64(),"total":588,"tasks":tasks,"activity":[]});
    data["tasks"][0] = json!({"id":"T0","state":"active","actor":"mcp-ada"});
    let head = std::env::temp_dir().join(format!("eo-task-legacy-{}.json", now.as_nanos()));
    std::fs::write(&head, data.to_string()).unwrap();
    let snapshot = load(&head, 2, None).unwrap();
    std::fs::remove_file(head).unwrap();
    let mut work = Work { snapshot, ..Default::default() };
    assert!(!work.has_pages());
    let warning = work.warning().unwrap();
    assert!(warning.contains("Partial") && warning.contains("512/588") && warning.contains("Restart"));
    assert_eq!(work.assignments("ada"), "Assignments incomplete");
    assert_eq!(work.assignments("bea"), "Assignments incomplete");
    let rows = work.rows(false);
    assert_eq!(rows.len(), 513); // Existing summary and tasks only.
    work.select(512, rows.len());
    assert_eq!(work.selected.as_deref(), Some("T511"));
    work.snapshot["assignments"] = json!({"mcp-ada":["T0"]});
    assert_eq!(work.assignments("ada"), "Assignments incomplete");

    work.snapshot["time"] = json!(0);
    assert!(work.warning().unwrap().contains("stale"));
    assert_eq!(work.assignments("ada"), "Assignments unavailable");
    work.error = Some("disconnected".into());
    assert!(work.warning().unwrap().contains("unavailable"));

    // A complete legacy file needs neither a page index nor an assignment map.
    work.error = None;
    work.snapshot["time"] = json!(now.as_secs_f64());
    work.snapshot["total"] = json!(512);
    work.snapshot.as_object_mut().unwrap().remove("assignments");
    assert!(work.warning().is_none());
    assert_eq!(work.assignments("ada"), "Current tasks · T0");
    work.snapshot.as_object_mut().unwrap().remove("total");
    assert!(work.warning().is_none());
    assert!(work.rows(false)[0].note.as_ref().unwrap().contains("512 of 512"));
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
