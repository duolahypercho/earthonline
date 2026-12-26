//! Local NPC planning uses the scene's scoped settings and status channel.
use crate::house_settings;
use eo_assets::material_record::Value;
use eo_sim::life::{LifeSim, PlannerStats};
use std::sync::Mutex;

const RECORD: &str = "npc/planning";
static LAST: Mutex<Option<PlannerStats>> = Mutex::new(None);

fn limits() -> Option<(usize, f64)> {
    house_settings::read(|s| {
        let here = crate::scoped_settings::in_city(s);
        let get = |param| {
            let v = s
                .resolve(&format!("{RECORD}.{param}"), &here, &Value::Own)
                .ok()?;
            house_settings::number(Some(v.value))
        };
        Some((get("residents")? as usize, get("interval_s")?))
    })?
}

pub(super) fn start(life: &mut LifeSim) {
    if start_worker(life) {
        house_settings::drawn(RECORD);
        follow(life, &mut None);
    }
}

pub(super) fn start_replay(life: &mut LifeSim) {
    if start_worker(life) {
        apply_limits(life, &mut None);
    }
}

fn start_worker(life: &mut LifeSim) -> bool {
    let config = eo_sim::world_mind::WorldMindConfig {
        seed: life.seed,
        ..Default::default()
    };
    if let Err(error) = life.enable_planner(config) {
        eprintln!("NPCs continuing with daily routines, local planner unavailable: {error}");
        return false;
    }
    true
}

pub(super) fn apply_limits(life: &mut LifeSim, seen: &mut Option<u64>) {
    let revision = house_settings::revision();
    if *seen != Some(revision) {
        if let Some((limit, interval)) = limits() {
            life.planner_limits(limit, interval);
        }
        *seen = Some(revision);
    }
}

pub(super) fn follow(life: &mut LifeSim, seen: &mut Option<u64>) {
    apply_limits(life, seen);
    if let Ok(mut last) = LAST.try_lock() {
        *last = life.planner_stats();
    }
}

pub(super) fn clear() {
    if let Ok(mut last) = LAST.lock() {
        *last = None;
    }
}

pub(crate) fn status() -> Option<serde_json::Value> {
    let stats = (*LAST.lock().ok()?)?;
    Some(serde_json::json!({
        "requests": stats.requests,
        "replies": stats.replies,
        "rejected": stats.rejected,
        "errors": stats.errors,
        "parse_errors": stats.parse_errors,
        "last_request_ms": stats.last_request_ms,
        "detours": stats.detours,
        "spoken": stats.spoken,
    }))
}

#[cfg(test)]
#[test]
fn npc_planner_controls_use_city_then_world_then_defaults() {
    house_settings::test_edit("{}");
    assert_eq!(limits(), Some((4, 10.)));
    house_settings::test_edit(
        r#"{"world":{"npc/planning.residents":2, "npc/planning.interval_s":20},"city/sf":{"npc/planning.residents":0}}"#,
    );
    assert_eq!(limits(), Some((0, 20.)));
    house_settings::test_edit(r#"{"world":{"npc/planning.residents":2}}"#);
    assert_eq!(limits(), Some((2, 10.)));
    house_settings::test_edit("{}");
}
