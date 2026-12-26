//! Native lamp channels for the same change points as the registered reference scene.
use anyhow::{Context, Result, ensure};
use eo_data::street_contract::{SignalHeadKind, SignalHeadSpec};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub struct Clock {
    changes: BTreeMap<String, Value>,
    tracks: Vec<Track>,
    crossing: Value,
    frames: usize,
    fallback: bool,
}
struct Track {
    id: String,
    ped: bool,
    protected: bool,
    changes: Vec<(usize, String)>,
}
impl Clock {
    pub fn read(path: &Path, frames: usize) -> Result<Self> {
        if !path.try_exists()? {
            println!("native signal clock: contract phases at 30 fps, no crossing offset");
            return Ok(Self {
                changes: BTreeMap::new(),
                tracks: vec![],
                crossing: Value::Null,
                frames,
                fallback: true,
            });
        }
        let data: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| {
            format!("run street_frame/signal_clock.py for {}", path.display())
        })?)?;
        let mut changes = BTreeMap::new();
        for row in data["heads"].as_array().context("missing schedule heads")? {
            let id = row["id"].as_str().context("missing schedule id")?;
            ensure!(
                changes.insert(id.to_owned(), row.clone()).is_none(),
                "duplicate schedule id {id}"
            );
        }
        Ok(Self {
            changes,
            tracks: vec![],
            crossing: data["selected_crossing"].clone(),
            frames,
            fallback: false,
        })
    }
    pub fn register(&mut self, id: &str, spec: &SignalHeadSpec, data: &Value) -> Result<u32> {
        let changes: Vec<(usize, String)> = if self.fallback {
            from_contract(spec, data, self.frames)?
        } else {
            let row = self
                .changes
                .remove(id)
                .with_context(|| format!("missing schedule for {id}"))?;
            ensure!(
                row["subtype"] == format!("{:?}", spec.kind) && row["junction"] == spec.junction_id,
                "stale schedule {id}"
            );
            serde_json::from_value(row["states"].clone())?
        };
        let ped = spec.kind == SignalHeadKind::PedCountdown;
        let protected = spec.kind == SignalHeadKind::ProtectedArrow4;
        ensure!(
            changes.first().is_some_and(|p| p.0 == 1)
                && changes.last().is_some_and(|p| p.0 <= self.frames)
                && changes.windows(2).all(|p| p[0].0 < p[1].0),
            "invalid signal clock for {id}"
        );
        for (_, s) in &changes {
            let valid = match s.as_str() {
                "red" => true,
                "green" | "amber" => !ped,
                "walk" => ped,
                "arrow" | "green_arrow" | "amber_arrow" => protected,
                _ => {
                    ped && s
                        .strip_prefix("clear:")
                        .and_then(|n| n.parse::<u32>().ok())
                        .is_some_and(|n| n > 0 && n < 100)
                }
            };
            ensure!(valid, "invalid aspect {s} for {id}");
        }
        let lamp = 2 * self.tracks.len() as u32;
        self.tracks.push(Track {
            id: id.to_owned(),
            ped,
            protected,
            changes,
        });
        Ok(lamp)
    }
    pub fn finish(&self) -> Result<()> {
        ensure!(
            self.changes.is_empty() && !self.tracks.is_empty(),
            "unmatched signal schedules"
        );
        let mut counts = BTreeMap::new();
        for frame in 0..self.frames {
            let words = self.words(frame);
            for (track, word) in self.tracks.iter().zip(words.chunks_exact(2)) {
                let (state, _) = track.state(frame);
                *counts
                    .entry(state.split(':').next().unwrap())
                    .or_insert(0usize) += 1;
                ensure!(word[0] <= 3 && word[1] <= 3, "invalid lamp word");
                if !track.protected {
                    ensure!(word[1] == 3, "spurious arrow");
                }
            }
        }
        println!(
            "native signal clock: {} heads, {} frames, {counts:?}, crossing {}",
            self.tracks.len(),
            self.frames,
            self.crossing
        );
        Ok(())
    }
    pub fn countdown(&self, channel: u32, index: usize) -> Option<usize> {
        self.tracks[(channel / 2) as usize]
            .state(index)
            .0
            .strip_prefix("clear:")?
            .parse()
            .ok()
    }
    pub fn words(&self, index: usize) -> Vec<u32> {
        self.tracks.iter().flat_map(|t| t.words(index)).collect()
    }
    pub fn report(&self, index: usize) -> Value {
        let heads: BTreeMap<_,_> = self.tracks.iter().map(|t| {
            let (state,age)=t.state(index);
            let lamps=t.words(index);
            (&t.id,json!({"aspect":state,"lamp":lamps[0],"arrow":t.protected.then_some(lamps[1]),"clearance_flash":state.starts_with("clear:").then_some(age<15)}))
        }).collect();
        json!({"selected_crossing": self.crossing,"heads":heads,"source":if self.fallback {"contract.json"} else {"signal_clock.json"}})
    }
}
// A standalone gzip packet contains the geometry and camera samples but not
// the optional walk-event timeline. Run its own junction plans at t = 0 then
// preserve the reference timings without an inferred crossing offset.
fn from_contract(
    spec: &SignalHeadSpec,
    data: &Value,
    frames: usize,
) -> Result<Vec<(usize, String)>> {
    let plan = data["signal_plans"]
        .as_array()
        .context("missing signal plans")?
        .iter()
        .find(|p| p["junction_id"] == spec.junction_id)
        .context("missing junction signal plan")?;
    let phases = plan["phases"].as_array().context("missing phases")?;
    let cycle = plan["cycle_s"].as_f64().context("missing signal cycle")?;
    ensure!(cycle > 0. && !phases.is_empty(), "invalid signal cycle");
    let arcs = data["traffic_graph"]["turn_arcs"]
        .as_array()
        .context("missing turn arcs")?;
    let lanes: std::collections::BTreeSet<_> = arcs
        .iter()
        .filter(|a| {
            a["from_lane_id"]
                .as_u64()
                .is_some_and(|lane| spec.lane_ids.contains(&lane))
        })
        .filter_map(|a| a["id"].as_u64())
        .collect();
    let ped = spec.kind == SignalHeadKind::PedCountdown;
    let mut crossing = None;
    if ped {
        let [x, _, z] = spec.pole_pos_3d;
        let (sin, cos) = spec.face_yaw_rad.sin_cos();
        let mut nearest = 6.;
        for phase in phases {
            for head in phase["ped_heads"]
                .as_array()
                .context("missing pedestrian records")?
            {
                if head["crosswalk_id"].as_u64().is_some_and(|cw|eo_street::sandbox::pedestrian_display(spec.id,cw)) {
                    crossing = head["crosswalk_id"].as_u64();
                    nearest = 0.;
                    continue;
                }
                let [a, b]: [[f64; 3]; 2] = serde_json::from_value(head["ends_3d"].clone())?;
                let [dx, dz] = [b[0] - a[0], b[2] - a[2]];
                let alignment = (dx * sin + dz * cos).abs() / dx.hypot(dz).max(0.01);
                let gap = (a[0] - x).hypot(a[2] - z).min((b[0] - x).hypot(b[2] - z));
                if alignment > 0.88 && gap < nearest {
                    nearest = gap;
                    crossing = head["crosswalk_id"].as_u64();
                }
            }
        }
    }
    let mut schedule = Vec::new();
    let mut start = 0.;
    for ph in phases {
        let green = ph["green_s"].as_f64().context("green duration")?;
        let yellow = ph["yellow_s"].as_f64().context("yellow duration")?;
        let red = ph["all_red_s"].as_f64().context("all red duration")?;
        let turns = ph["protected_turns"]
            .as_array()
            .context("protected turns")?;
        let governs = |v: &Value| v.as_u64().is_some_and(|id| lanes.contains(&id));
        let left = turns.iter().any(governs);
        let through = ["vehicle_movements", "permissive_turns"]
            .iter()
            .flat_map(|k| ph[*k].as_array().into_iter().flatten())
            .any(|v| !turns.contains(v) && governs(v));
        let assigned = ph["id"]
            .as_u64()
            .is_some_and(|id| spec.phase_ids.contains(&(id as u32)));
        let allow = through || (!left && assigned);
        let arrow = spec.kind == SignalHeadKind::ProtectedArrow4 && left;
        let action = match (allow, arrow) {
            (true, true) => "green_arrow",
            (true, false) => "green",
            (false, true) => "arrow",
            _ => "red",
        };
        let walk = ph["ped_heads"]
            .as_array()
            .context("pedestrian phases")?
            .iter()
            .find(|h| crossing.is_some() && h["crosswalk_id"].as_u64() == crossing)
            .map(|h| {
                (
                    h["walk_s"].as_f64().unwrap_or(0.),
                    h["fdw_s"].as_f64().unwrap_or(0.),
                )
            });
        schedule.push((start, green, yellow, action, walk));
        start += green + yellow + red;
    }
    ensure!((start - cycle).abs() < 0.001, "inconsistent phase lengths");
    let mut changes: Vec<(usize, String)> = Vec::new();
    for index in 0..frames {
        let local = (index as f64 / 30.) % cycle;
        let (start, green, yellow, action, walk) = schedule
            .iter()
            .rev()
            .find(|q| q.0 <= local)
            .context("missing first phase")?;
        let age = local - start;
        let state = if ped {
            match walk {
                Some((walk, _)) if age < *walk => "walk".into(),
                Some((walk, fdw)) if age < walk + fdw => {
                    format!("clear:{}", (walk + fdw - age).ceil() as usize)
                }
                _ => "red".into(),
            }
        } else if age < *green {
            (*action).to_owned()
        } else if age < green + yellow && *action != "red" {
            if *action == "arrow" {
                "amber_arrow".into()
            } else {
                "amber".into()
            }
        } else {
            "red".into()
        };
        if changes.last().is_none_or(|q| q.1 != state) {
            changes.push((index + 1, state));
        }
    }
    Ok(changes)
}

impl Track {
    fn state(&self, index: usize) -> (&str, usize) {
        // Frame numbers in the schedule start at one, camera indices at zero.
        let entry = &self.changes[self
            .changes
            .partition_point(|(start, _)| *start <= index + 1)
            - 1];
        (&entry.1, index + 1 - entry.0)
    }
    fn words(&self, index: usize) -> [u32; 2] {
        let (state, age) = self.state(index);
        match state {
            "walk" => [2, 3],
            "red" if self.ped => [1, 3],
            "green" => [2, 3],
            "amber" => [1, 3],
            "arrow" => [0, 2],
            "amber_arrow" => [0, 1],
            "green_arrow" => [2, 2],
            "red" => [0, 3],
            _ => [u32::from(age < 15), 3],
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flash_and_phase_boundaries() {
        let ped = Track {
            id: "ped".into(),
            ped: true,
            protected: false,
            changes: vec![
                (1, "walk".into()),
                (3, "clear:7".into()),
                (33, "red".into()),
            ],
        };
        assert_eq!(ped.words(1), [2, 3]);
        assert_eq!(ped.words(2), [1, 3]);
        assert_eq!(ped.words(16), [1, 3]);
        assert_eq!(ped.words(17), [0, 3]);
        assert_eq!(ped.words(32), [1, 3]);
        let arrow = Track {
            id: "vehicle".into(),
            ped: false,
            protected: true,
            changes: vec![
                (1, "arrow".into()),
                (3, "amber_arrow".into()),
                (4, "green_arrow".into()),
                (5, "red".into()),
            ],
        };
        assert_eq!(arrow.words(0), [0, 2]);
        assert_eq!(arrow.words(2), [0, 1]);
        assert_eq!(arrow.words(3), [2, 2]);
        assert_eq!(arrow.words(4), [0, 3]);
    }
}
