//! Private offscreen play only. Drive the same editor event queue and record
//! the actual displayed task IDs, after the normal navigation proof closes.
use super::*;
use eo_ui::photo::{EditorProject, PhotoPanel};
use winit::keyboard::KeyCode;

pub(super) struct Check {
    started: Instant,
    step: Step,
    pages: Vec<Value>,
}

#[derive(Clone, Copy)]
enum Step {
    Open,
    First,
    Last,
    Return,
    Closed,
}

impl Session {
    pub(super) fn check_editor_input(
        &mut self,
        panel: Option<&PhotoPanel>,
        viewport: [u32; 2],
        fov: f32,
    ) -> Result<bool> {
        let Some(mut check) = self.paging_check.take() else {
            if !self.check_input(panel, viewport, fov)? {
                return Ok(false);
            }
            if std::env::var_os("EO_EDITOR_TASK_FEED").is_none() {
                return Ok(true);
            }
            ensure!(
                self.window_key(KeyCode::F2, false, false),
                "F2 refused task navigation"
            );
            self.paging_check = Some(Box::new(Check {
                started: Instant::now(),
                step: Step::Open,
                pages: Vec::new(),
            }));
            return Ok(false);
        };
        if check.advance(self, panel, viewport)? {
            return Ok(true);
        }
        self.paging_check = Some(check);
        Ok(false)
    }
}

impl Check {
    fn advance(
        &mut self,
        session: &mut Session,
        panel: Option<&PhotoPanel>,
        viewport: [u32; 2],
    ) -> Result<bool> {
        let title = panel.and_then(|p| p.title.as_deref());
        match self.step {
            Step::Open => {
                ensure!(title == Some("Create"), "F2 did not reopen the editor");
                let tasks = PAGES
                    .iter()
                    .position(|(name, _)| *name == "Tasks")
                    .context("Missing Tasks tab")?;
                for _ in tasks..PAGES.len() {
                    ensure!(
                        session.window_key(KeyCode::PageUp, false, false),
                        "Tasks navigation refused"
                    );
                }
                self.step = Step::First;
                return Ok(false);
            }
            Step::Closed => {
                ensure!(
                    title.is_none() && session.drawer.page(&session.scene).is_none(),
                    "Tasks still cover play"
                );
                let out = std::fs::File::create(session.dir.join("editor-pages.json"))?;
                serde_json::to_writer(
                    out,
                    &json!({"closed_frame":session.frame,"pages":self.pages}),
                )?;
                eprintln!(
                    "Editor Tasks confirmed on frame {} ({} page observations)",
                    session.frame,
                    self.pages.len()
                );
                return Ok(true);
            }
            _ => {}
        }
        ensure!(title == Some("Tasks"), "Navigation missed Tasks");
        let p = panel.context("No task panel")?;
        // The journal can complete a read just after a frame was presented.
        // Wait until a pointer hit would still belong to that same presentation.
        if session.work.warning().is_some() || !session.work.accepts_pointer() {
            ensure!(
                self.started.elapsed().as_secs() < 30,
                "Waiting for task pages: {:?}",
                session.work.warning()
            );
            return Ok(false);
        }
        let (page, count, ids) = displayed_tasks(p)?;
        self.pages.push(
            json!({"frame":session.frame, "seq":session.work.latest_seq(),
            "page":page, "count":count, "ids":ids}),
        );
        match self.step {
            Step::First if count > 1 => {
                ensure!(
                    page == 1 && p.selected == 0,
                    "Task pages did not start on page one"
                );
                // Click the back half of the first row in the release viewport.
                let back = [viewport[0] as f32 - 240., 108.];
                ensure!(
                    session.editor_pointer(p, viewport, back, None),
                    "Task page pointer missed the control"
                );
                self.step = Step::Last;
            }
            Step::Last => {
                ensure!(
                    page == count && page > 1,
                    "Pointer failed to reach the last task page"
                );
                ensure!(
                    session.window_key(KeyCode::ArrowRight, false, false),
                    "Keyboard page turn refused"
                );
                self.step = Step::Return;
            }
            Step::First | Step::Return => {
                ensure!(
                    page == 1,
                    "Keyboard failed to return to the first task page"
                );
                ensure!(
                    session.window_key(KeyCode::Escape, false, false),
                    "Cannot leave Tasks"
                );
                self.step = Step::Closed;
            }
            _ => unreachable!(),
        }
        Ok(false)
    }
}

fn displayed_tasks(panel: &PhotoPanel) -> Result<(usize, usize, Vec<&str>)> {
    let mut rows = panel.rows.iter().peekable();
    let (page, count) = if rows.peek().is_some_and(|r| r.label == "Task page") {
        let control = rows.next().unwrap();
        ensure!(
            !control
                .note
                .as_deref()
                .is_some_and(|s| s.starts_with("Loading")),
            "Task page not settled"
        );
        let (page, count) = control
            .value
            .split_once(" / ")
            .context("Invalid task page number")?;
        (page.parse::<usize>()?, count.parse::<usize>()?)
    } else {
        (1, 1)
    };
    ensure!(
        rows.next().is_some_and(|r| r.label == "In progress"),
        "No current task count"
    );
    let ids = rows
        .map(|r| r.label.split_whitespace().next().context("Missing task ID"))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!ids.is_empty(), "Tasks showed no work");
    Ok((page, count, ids))
}

#[test]
fn engine_dock_paging_proof_reads_the_presented_rows_only_after_the_load() {
    use eo_ui::photo::PhotoRow;
    let rows = vec![
        PhotoRow::new("Task page", "9 / 9".into(), None),
        PhotoRow::new("In progress", "1 active".into(), None),
        PhotoRow::new("Q-513  Worker", "ready".into(), None),
    ];
    let mut panel = PhotoPanel::editor(["Tasks"], 0, rows, 0, String::new(), None).unwrap();
    assert_eq!(displayed_tasks(&panel).unwrap(), (9, 9, vec!["Q-513"]));
    panel.rows[0].note = Some("Loading page 1".into());
    assert!(displayed_tasks(&panel).is_err());
    panel.rows.remove(0);
    assert_eq!(displayed_tasks(&panel).unwrap(), (1, 1, vec!["Q-513"]));
    panel
        .rows
        .insert(0, PhotoRow::new("Task service", "Stale".into(), None));
    assert!(displayed_tasks(&panel).is_err());
}
