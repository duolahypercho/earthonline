//! Bounded commands from live play to the fixed-step owner. Snapshots are
//! opt-in. No camera or model worker ever borrows the simulation.
use eo_agents::pose_pool::InteractionDiagnostics;
use eo_sim::{cafe::MenuItem, life::LifeSim};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, Default, serde::Serialize)]
struct Controls {
    enabled: Option<bool>,
    motion: Option<bool>,
    llm: Option<bool>,
    voice: Option<bool>,
    follow: Option<u32>,
    diagnostics: bool,
}
#[derive(Clone, Copy)]
enum Action {
    Interrupt(u32),
    Wave(u32),
    Stock(u32, MenuItem, u32),
    Balance(u32, u32),
}
#[derive(Default)]
struct State {
    controls: Controls,
    pending: VecDeque<Action>,
    report: Value,
    poses: Vec<InteractionDiagnostics>,
    pose_time: Option<f64>,
    point: Option<[f64; 3]>,
    receipt: Value,
    sequence: u64,
}
static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);
static REQUEST: AtomicBool = AtomicBool::new(false);
static CAPTURE: AtomicBool = AtomicBool::new(false);
static LIVE_PLANNING: AtomicBool = AtomicBool::new(false);

pub(super) fn planning() -> bool {
    LIVE_PLANNING.load(Ordering::Acquire)
}
static MOTION: AtomicBool = AtomicBool::new(false);
static VOICE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

// Follow the live feature choices at the start of the replay without
// claiming its pending gestures, ledger edits, camera pin or reports.
pub(super) fn configure_replay(life: &mut LifeSim) {
    let controls = STATE.lock().unwrap().controls;
    life.enable_cafe_life = controls.enabled.unwrap_or_else(crate::shops::life);
    let planner = life.planner_stats().is_some();
    let requested = controls.llm.unwrap_or(planner);
    if requested && !planner {
        super::planning::start_replay(life);
    } else if !requested && planner {
        life.disable_planner();
    }
    life.enable_behavior |= requested;
}

pub(crate) fn enabled() -> bool {
    STATE
        .lock()
        .unwrap()
        .controls
        .enabled
        .unwrap_or_else(crate::shops::life)
}

pub(crate) fn voice() -> Option<bool> {
    match VOICE.load(Ordering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}
pub(super) fn start(motion: bool) {
    MOTION.store(motion, Ordering::Relaxed);
    let mut s = STATE.lock().unwrap();
    s.point = None;
    s.poses.clear();
    s.pose_time = None;
    s.report = Value::Null;
    eo_agents::npc_live_motion::set_enabled(s.controls.motion.unwrap_or(motion));
}
pub(crate) fn features() -> Value {
    json!({"controls":Controls::default(),
 "enabled":"bool or null for launch setting. Requires --npc-life --walk-in-shops --enterable-houses --house-plans at startup. Existing shop layouts stream near the player.",
 "motion":"bool or null for startup --npc-live-motion. Uses installed motion library.",
 "follow":"resident id (0..4294967294) or null to release. Coordinates in metres, Y up.",
 "diagnostics":"bool, default false. At 5 Hz, list up to 24 nearby residents by cid, 32 active customers or staff, 128 contacts and 32 visible poses. The followed resident comes first. Object IDs are decimal strings. retained_residents includes dormant identities and excludes visiting proxies.",
 "wave":"One-shot greeting to the resident in the active follow camera. Uses the player wave, memory, gaze and response. No player movement. Check receipt.",
 "interrupt":"One-shot resident id. Pauses a nearby resident at a safe point. Crossing, driving and unavailable residents decline. Check receipt.",
 "stock":{"venue":"venue id","item":["espresso","cappuccino"],"count":"0..4294967295 servings"},
 "balance":{"cid":"resident id","cents":"0..4294967295 cents"},
 "voice":"bool or null for startup --npc-voice. Explicit true keeps local speech ready across clips. A muted host animates speech on the simulation clock. Record speech separately to include it in a clip.",
 "llm":"bool or null for startup --npc-llm-mind. Uses the configured local Qwen3 server. Deterministic fallback on timeout. Wait in ms, duration in s.",
 "locations":"earth_status.residents. Poses in world metres, joint changes in radians. Samples report simulation seconds."})
}
pub(crate) fn status() -> Value {
    let s = STATE.lock().unwrap();
    let mut rows = json!(s.poses);
    if let Some(rows) = rows.as_array_mut() {
        for row in rows {
            if let Some(id) = row.get("object_id").and_then(Value::as_u64) {
                row["object_id"] = json!(id.to_string());
            }
        }
    }
    json!({"controls":s.controls, "motion_active":eo_agents::npc_live_motion::enabled(),
 "simulation":s.report, "follow_point":s.point, "poses":rows,"pose_time_s":s.pose_time,"receipt":s.receipt,"pending":s.pending.len()})
}
/// A delayed update must not be mistaken for an absent citizen. The game
/// can be several districts away from the camera while the worker catches up.
pub(crate) enum FollowPoint {
    Pending,
    Missing,
    Ready([f64; 3]),
}
pub(crate) fn follow_point(id: u32) -> FollowPoint {
    let Ok(s) = STATE.try_lock() else {
        return FollowPoint::Pending;
    };
    if s.controls.follow != Some(id) {
        return FollowPoint::Pending;
    }
    match s.point {
        Some(p) => FollowPoint::Ready(p),
        None if REQUEST.load(Ordering::Acquire) => FollowPoint::Pending,
        None => FollowPoint::Missing,
    }
}
fn parse(mut c: Controls, v: &Value) -> Result<(Controls, Option<Action>), String> {
    fn uint(v: &Value) -> Result<u32, String> {
        v.as_u64()
            .and_then(|n| n.try_into().ok())
            .ok_or("expected unsigned 32-bit integer".into())
    }
    fn id(v: &Value) -> Result<u32, String> {
        let x = uint(v)?;
        if x == u32::MAX {
            return Err("reserved id".into());
        }
        Ok(x)
    }
    fn boolean(v: &Value) -> Result<bool, String> {
        v.as_bool().ok_or("expected boolean".into())
    }
    let mut action = None;
    for (k, x) in v.as_object().ok_or("residents needs an object")? {
        let a = match k.as_str() {
            "enabled" => {
                c.enabled = (!x.is_null()).then(|| boolean(x)).transpose()?;
                continue;
            }
            "motion" => {
                c.motion = (!x.is_null()).then(|| boolean(x)).transpose()?;
                continue;
            }
            "diagnostics" => {
                c.diagnostics = boolean(x)?;
                continue;
            }
            "follow" => {
                c.follow = (!x.is_null()).then(|| id(x)).transpose()?;
                continue;
            }
            "voice" | "llm" => {
                let value = (!x.is_null()).then(|| boolean(x)).transpose()?;
                if k == "voice" {
                    c.voice = value;
                } else {
                    c.llm = value;
                }
                continue;
            }
            "interrupt" => Action::Interrupt(id(x)?),
            "wave" => Action::Wave(id(x)?),
            "stock" if x.as_object().is_some_and(|m| m.len() == 3) => Action::Stock(
                id(&x["venue"])?,
                match x["item"].as_str() {
                    Some("espresso") => MenuItem::Espresso,
                    Some("cappuccino") => MenuItem::Cappuccino,
                    _ => return Err("unknown item".into()),
                },
                uint(&x["count"])?,
            ),
            "balance" if x.as_object().is_some_and(|m| m.len() == 2) => {
                Action::Balance(id(&x["cid"])?, uint(&x["cents"])?)
            }
            _ => return Err(format!("unknown or invalid residents.{k}")),
        };
        if action.replace(a).is_some() {
            return Err("one resident action per change".into());
        }
    }
    Ok((c, action))
}
pub(crate) fn validate(v: &Value) -> Result<(), String> {
    parse(Controls::default(), v).map(|_| ())
}
pub(crate) fn apply(v: &Value) -> Result<(), String> {
    let mut s = STATE.lock().unwrap();
    let (c, a) = parse(s.controls, v)?;
    if let Some(action) = a {
        if s.pending.len() >= 16 {
            return Err("resident command queue full".into());
        }
        s.pending.push_back(action);
    }
    if s.controls.follow != c.follow {
        s.point = None;
    }
    if !c.diagnostics {
        s.report = Value::Null;
        s.poses.clear();
        s.pose_time = None;
    }
    s.controls = c;
    VOICE.store(
        match c.voice {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Release,
    );
    eo_agents::npc_live_motion::set_enabled(c.motion.unwrap_or(MOTION.load(Ordering::Relaxed)));
    CAPTURE.store(c.diagnostics, Ordering::Release);
    LIVE_PLANNING.store(c.llm == Some(true), Ordering::Release);
    REQUEST.store(true, Ordering::Release);
    Ok(())
}
/// Capture every consumed focus, including brief jumps between status reports.
#[derive(Default, serde::Serialize)]
pub(super) struct StreamDiagnostics {
    previous_focus: Option<[f64; 2]>,
    last_focus_delta_m: f64,
    max_focus_delta_m: f64,
    streams: u64,
    added_tiles: usize,
    removed_tiles: usize,
    last_stream_focus: Option<[f64; 2]>,
    max_stream_delta_m: f64,
    stream: eo_sim::world::PhaseTime,
    stations: eo_sim::world::PhaseTime,
    stalls: eo_sim::world::PhaseTime,
}

impl StreamDiagnostics {
    pub(super) fn focus(&mut self, focus: [f64; 2]) {
        self.last_focus_delta_m = self.previous_focus.replace(focus)
            .map_or(0.0, |p| (focus[0] - p[0]).hypot(focus[1] - p[1]));
        self.max_focus_delta_m = self.max_focus_delta_m.max(self.last_focus_delta_m);
    }

    pub(super) fn streamed(
        &mut self,
        focus: [f64; 2],
        tiles: (usize, usize),
        elapsed: std::time::Duration,
    ) {
        self.streams += 1;
        self.added_tiles += tiles.0;
        self.removed_tiles += tiles.1;
        if let Some(p) = self.last_stream_focus.replace(focus) {
            self.max_stream_delta_m = self.max_stream_delta_m.max((focus[0] - p[0]).hypot(focus[1] - p[1]));
        }
        self.stream.record(elapsed);
    }

    pub(super) fn stations(&mut self, elapsed: std::time::Duration) {
        self.stations.record(elapsed);
    }

    pub(super) fn stalls(&mut self, elapsed: std::time::Duration) {
        self.stalls.record(elapsed);
    }
}

#[derive(Default)]
pub(super) struct Monitor {
    next: f64,
    controls: Controls,
    launch: Option<(bool, bool)>,
}
impl Monitor {
    pub(super) fn step(
        &mut self,
        life: &mut LifeSim,
        time: f64,
        region_hour: f64,
        default: bool,
        focus: [f64; 2],
        timing: Option<(&eo_sim::world::AdvanceDiagnostics, &StreamDiagnostics)>,
    ) {
        let first = self.launch.is_none();
        let (planner, behavior) = *self
            .launch
            .get_or_insert_with(|| (life.planner_stats().is_some(), life.enable_behavior));
        let mut force = false;
        if (first || REQUEST.load(Ordering::Acquire))
            && let Ok(mut s) = STATE.try_lock()
        {
            self.controls = s.controls;
            life.enable_cafe_life = self.controls.enabled.unwrap_or(default);
            if life.followed_citizen() != self.controls.follow
                && !life.follow_citizen(self.controls.follow)
            {
                life.follow_citizen(None);
                s.receipt = json!({"follow":self.controls.follow,"accepted":false});
            }
            if let Some(cmd) = s.pending.pop_front() {
                let (kind, id, ok) = match cmd {
                    Action::Interrupt(cid) => ("interrupt", cid, life.interrupt_resident(cid)),
                    Action::Wave(cid) => ("wave", cid, life.wave_at_followed(cid, time)),
                    Action::Stock(vid, item, n) => {
                        ("stock", vid, life.set_cafe_stock(vid, item, n))
                    }
                    Action::Balance(cid, n) => ("balance", cid, life.set_cafe_balance(cid, n)),
                };
                s.sequence += 1;
                s.receipt = json!({"sequence":s.sequence,"action":kind,"id":id,"accepted":ok,"time_s":time});
            }
            REQUEST.store(!s.pending.is_empty(), Ordering::Release);
            force = true;
        }
        life.enable_cafe_life = self.controls.enabled.unwrap_or(default);
        if force {
            let requested = self.controls.llm.unwrap_or(planner);
            if requested && life.planner_stats().is_none() {
                super::planning::start(life);
            } else if !requested && life.planner_stats().is_some() {
                life.disable_planner();
                super::planning::clear();
            }
            life.enable_behavior = behavior || requested;
        }
        if self.controls.follow.is_some() {
            if self.controls.voice == Some(true) {
                life.preview_followed_greeting(time);
            }
            let p = life.followed_position();
            if let Ok(mut s) = STATE.try_lock()
                && s.controls.follow == self.controls.follow
            {
                s.point = p;
            }
        }
        if !self.controls.diagnostics || !force && time < self.next {
            return;
        }
        self.next = time + 0.2;
        // Keep the observed person's contacts, carried objects, and active
        // fixtures ahead of unused shelves when diagnostics reach the cap.
        let focus_id = life.followed_citizen();
        let nearby = |pos: [f64; 2]| (pos[0] - focus[0]).powi(2) + (pos[1] - focus[1]).powi(2);
        let mut ids: Vec<_> = life
            .citizens
            .iter()
            .filter(|c| c.materialized || Some(c.id) == focus_id)
            .collect();
        ids.sort_unstable_by(|a, b| {
            (Some(a.id) != focus_id)
                .cmp(&(Some(b.id) != focus_id))
                .then_with(|| nearby(a.pos).total_cmp(&nearby(b.pos)))
                .then(a.id.cmp(&b.id))
        });
        let residents:Vec<_>=ids.iter().take(24).map(|c|{
            json!({"cid":c.id,"present":c.materialized,"block":c.active_block,"position_xz":c.pos,
                   "occupation":format!("{:?}",c.profile.occupation),"speed_m_s":c.speed})
        }).collect();
        let profile=ids.first().filter(|c| Some(c.id)==focus_id).map(|c|{
            let p=c.personality;
            let v=life.citizen_voice_profile(c.id);
            json!({"cid":c.id,"sociability":p.sociability,"patience":p.patience,"volatility":p.volatility,
                   "punctuality":p.punctuality,"memories":life.citizen_memory_count(c.id),
                   "voice_id":v.voice_seed.to_string(),"speaking_rate":v.speaking_rate,
                   "held":format!("{:?}",c.held_prop)})
        });
        let mut active: Vec<_> = life.active_cafe_decisions().collect();
        active.sort_unstable_by(|a, b| {
            (Some(a.cid) != focus_id)
                .cmp(&(Some(b.cid) != focus_id))
                .then_with(|| {
                    nearby([a.target[0], a.target[2]])
                        .total_cmp(&nearby([b.target[0], b.target[2]]))
                })
                .then(a.cid.cmp(&b.cid))
        });
        let mut people = Vec::new();
        for d in active.iter().take(32) {
            let Some(c) = life.citizens.get(d.actor_index).filter(|c| c.id == d.cid) else {
                continue;
            };
            people.push(json!({"decision":d,"feet":[c.pos[0],c.y,c.pos[1]],"yaw":c.yaw,"speed_m_s":c.speed,"present":c.materialized,"block":c.active_block}));
        }
        let mut shops: Vec<_> = life
            .venues
            .all()
            .iter()
            .filter(|v| v.cafe.is_some())
            .collect();
        shops.sort_unstable_by(|a, b| {
            nearby([a.door_center[0], a.door_center[2]])
                .total_cmp(&nearby([b.door_center[0], b.door_center[2]]))
                .then(a.id.cmp(&b.id))
        });
        let venues:Vec<_>=shops.iter().take(16)
            .map(|v|json!({"id":v.id,"name":v.name,"building":v.building_id,"door":v.door_center,"door_open":v.door_open,"outside":v.entrance_outside,"inside":v.entrance_inside,
                "physical_door": life.interactions.door_leaf(v.id).map(|leaf| json!({
                    "clearance_m":leaf.clearance, "blocked":leaf.blocked,"locked":leaf.locked,
                    "passable":leaf.passable(),"latch":leaf.latch, "request":life.interactions.door_request(v.id)})),
                "staff":v.counter.as_ref().map(|c|c.barista),
                "line":v.checkout_lanes.iter().map(|l|l.queue.len()+usize::from(l.active_shopper_id!=eo_sim::output::ID_NONE)).sum::<usize>(),
                "state":v.counter.as_ref().map(|c|format!("{:?}",c.day)),"orders":v.counter.as_ref().map(|c|c.ordered.len()),"ready":v.counter.as_ref().map(|c|c.ready.len())})).collect();
        let mut objects: Vec<_> = life.interactions.contacts().collect();
        let rank = |c: &eo_sim::interaction::Contact| {
            if focus_id.is_some()
                && (c.owner == focus_id || c.occupant == focus_id || c.reserved == focus_id)
            {
                0
            } else if c.owner.is_some() {
                1
            } else if c.occupant.is_some() || c.reserved.is_some() {
                2
            } else {
                3
            }
        };
        objects.sort_unstable_by_key(|o| (rank(o), o.id));
        let contacts: Vec<_> = objects
            .iter()
            .take(128)
            .map(|o| {
                let mut row = json!(o);
                row["id"] = json!(o.id.to_string());
                row["support"] = json!(life.interactions.on_surface(o.id).map(|n| n.to_string()));
                row
            })
            .collect();
        let stats = life.dialogue_stats();
        let lines:Vec<_>=life.recent_dialogue_events().iter().rev().filter(|e|!e.lookahead_prebuffer && (e.exchange || Some(e.speaker_id)==focus_id)).take(8)
 .map(|e|json!({"speaker":e.speaker_id,"listener":e.listener_id,"text":e.text,"start_s":e.started_at_s,"duration_s":e.est_duration_s,"cut":e.interrupt_speaker,"model":e.pre_authored_by_llm})).collect();
        let hour = life.resident_hour(region_hour, time).rem_euclid(24.0);
        let report = json!({"time_s":time,"simulation_hour":hour,"enabled":life.enable_cafe_life,"residents":life.citizens.len(),"retained_residents":life.resident_count(), "venues":venues,"nearby":residents,"active_count":active.len(),"profile":profile,"contact_count":objects.len(),"focus_xz":focus,
 "people":people,"following":life.followed_activity(),"interrupted":life.followed_citizen().is_some_and(|id|life.resident_interrupted(id)),"planner":life.planner_stats().is_some(),"planner_stats":life.planner_stats(),"followed":life.followed_citizen().and_then(|cid|life.cafe_decision(cid)),
 "contacts":contacts,"activity":life.cafe_diagnostics(),
 "timing":timing.map(|(clock,stream)|json!({"clock":clock,"stream":stream})),
 "speech":{"turns":stats.exchange_turns,"model_turns":stats.exchange_model_turns,"requests":stats.exchange_requests,"late":stats.exchange_late_results,"interruptions":stats.exchange_interruptions,"max_wait_ms":stats.exchange_max_wait_ms,"recent":lines}});
        if let Ok(mut s) = STATE.try_lock()
            && s.controls.diagnostics
        {
            s.report = report;
        }
    }
}
pub(super) fn capturing() -> bool {
    CAPTURE.load(Ordering::Acquire)
}
pub(super) fn poses(
    time: f64,
    rows: &[InteractionDiagnostics],
    before: &[[f32; 3]],
    after: impl Fn(usize) -> Option<[f32; 3]>,
) {
    if !capturing() {
        return;
    }
    let Ok(mut s) = STATE.try_lock() else { return };
    if s.pose_time.is_some_and(|t| time >= t && time - t < 0.2) {
        return;
    }
    s.poses.clear();
    s.pose_time = Some(time);
    let pinned = s.controls.follow;
    let pairs = rows.iter().copied().zip(before);
    for (mut row, old) in pairs
        .clone()
        .filter(|(row, _)| Some(row.citizen_id) == pinned)
        .chain(pairs.filter(|(row, _)| Some(row.citizen_id) != pinned))
        .take(32)
    {
        let Some(p) = after(row.agent_index as usize) else {
            continue;
        };
        row.translate_actor(glam::Vec3::from(p) - glam::Vec3::from(*old));
        s.poses.push(row);
    }
}
#[test]
fn resident_phase_diagnostics_retain_short_focus_jumps_between_reports() {
    let mut stream = StreamDiagnostics::default();
    let door = [2190.1, -260.7];
    let player = [-5053.0, 1124.3];
    stream.focus(door);
    stream.streamed(door, (12, 0), std::time::Duration::from_millis(20));
    stream.focus(player);
    stream.streamed(player, (17, 12), std::time::Duration::from_millis(6200));
    stream.focus(door);
    stream.streamed(door, (12, 17), std::time::Duration::from_millis(1800));
    stream.focus(door);
    let data = json!(stream);
    assert_eq!(data["last_focus_delta_m"], 0.);
    assert!(data["max_focus_delta_m"].as_f64().unwrap() > 7300.);
    assert_eq!(data["streams"], 3);
    assert_eq!(data["added_tiles"], 41);
    assert_eq!(data["removed_tiles"], 29);
    assert_eq!(data["stream"]["max_ms"], 6200.);
    assert_eq!(data["stream"]["last_ms"], 1800.);
}

#[test]
fn resident_controls_round_trip_and_reject_ambiguous_actions() {
    let (c, a) = parse(
        Controls::default(),
        &json!({"enabled":true,"follow":42,"motion":false,"voice":true,"llm":false,"interrupt":42}),
    )
    .unwrap();
    assert!(matches!(a, Some(Action::Interrupt(42))));
    let (again, action) = parse(Controls::default(), &json!(c)).unwrap();
    assert_eq!(again.follow, Some(42));
    assert_eq!(again.voice, Some(true));
    assert_eq!(again.llm, Some(false));
    assert!(action.is_none());
    for v in [
        json!({"interrupt":-1}),
        json!({"interrupt":10,"wave":10}),
        json!({"stock":{"venue":0,"item":"milk","count":1}}),
        json!({"balance":{"cid":2,"cents":30},"interrupt":3}),
        json!({"follow":u32::MAX}),
        json!({"enabled":"true"}),
    ] {
        assert!(validate(&v).is_err())
    }
}
