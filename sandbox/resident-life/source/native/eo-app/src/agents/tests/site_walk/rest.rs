//! An isolated lunch-break trial from an already measured sidewalk start.
//! The visitor asks to rest, not to order a meal. Every later position,
//! interaction and door sample comes from the same fixed-step native owner.
use super::*;
use eo_sim::{
    cafe::Day,
    interaction::{Use, fixture, is_door_handle},
    life::VenueStage,
    output::{HeldPropKind, ID_NONE},
};
use std::time::Instant;

const HOUR: f64 = 13.5;
const STALL_TICKS: usize = 30 * 60;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    resident: u32,
    place: u32,
    seconds: u32,
    onward: u32,
    source: String,
}

#[derive(Default)]
struct Trace {
    ticks: usize,
    entered: Option<usize>,
    located: Option<usize>,
    arrived: Option<usize>,
    seated: Option<usize>,
    rise: Option<usize>,
    exit: Option<usize>,
    onward: Option<usize>,
    grip_in: Option<usize>,
    grip_out: Option<usize>,
    pass_in: Option<usize>,
    pass_out: Option<usize>,
    crossed_out: Option<usize>,
    travel: f64,
    max_step: f64,
    peak_ms: f64,
    over: usize,
    last: Option<Point>,
    end_zone: Option<u32>,
    phase: String,
    setup: Value,
}

fn record(out: &mut BufWriter<File>, trace: &mut Trace, frame: &Value) -> Result<()> {
    if trace.ticks != 0 {
        out.write_all(b",")?;
    }
    serde_json::to_writer(&mut *out, frame)?;
    trace.ticks += 1;
    Ok(())
}

fn start_visit(
    life: &mut LifeSim,
    net: &Network,
    fleet: &Fleet,
    p: &Pilot,
    map: &Map,
    dest: &Destination,
    start: u32,
    binding: &Binding,
    req: &Request,
    trace: &mut Trace,
) -> Result<u32> {
    let venue = binding.service.venue;
    let seat = binding
        .reachable
        .iter()
        .find(|s| s.at == p.station)
        .context("missing measured station")?;
    let room = life.venues.get(venue).context("missing rest venue")?;
    let (chair, pan) = room
        .measured_pan(seat.slot)
        .context("missing rest cushion")?;
    let place = life.places.get(req.place).context("missing café tenant")?;
    let goal = place.door.pos;
    let c = &life.citizens[ID as usize];
    let lunch = c
        .schedule
        .iter()
        .rposition(|b| b.start_hour <= HOUR)
        .context("no lunch block")?;
    let following = c.schedule.get(lunch + 1).context("no next work block")?;
    ensure!(
        req.resident == ID
            && req.place == p.place
            && req.place == map.place
            && (1..=3600).contains(&req.seconds)
            && !req.source.trim().is_empty()
            && req.source.len() <= 512
            && req.onward == c.work_place
            && following.place_id == req.onward
            && following.place_kind == eo_data::places::PlaceKind::Workplace
            && c.schedule[lunch].place_kind == eo_data::places::PlaceKind::Restaurant
            && HOUR + f64::from(req.seconds) / 3600. < following.start_hour
            && place.is_open(HOUR)
            && room.cafe.as_ref().is_some_and(|r| r.open_at(HOUR))
            && room
                .counter
                .as_ref()
                .is_some_and(|counter| counter.barista == ID_NONE)
            && chair.venue == venue
            && chair.slot == seat.slot
            && pan == dest.face
            && life.spatial_visit(ID).is_none()
            && !life.spatial_resting(ID),
        "ineligible lunch, café, chair, or return address"
    );
    let start_point = map.survey.mesh.point(start);
    let focus = [start_point[0], start_point[2]];
    let population = life.citizens.len();
    let before = life.resident_balance_cents(ID);
    life.set_daily_residents(&[ID])?;
    life.enable_cafe_life = true;
    ensure!(
        life.require_scheduled_cafe_staff(req.place),
        "could not prevent generated opening staff"
    );
    // This trial supplies only the already-open public room condition.
    // No counter worker, account balance, customer ticket or meal is supplied.
    let counter = life
        .venues
        .get_mut(venue)
        .and_then(|v| v.counter.as_mut())
        .context("missing café open-day state")?;
    counter.day = Day::Open;
    // One ordinary clock step establishes service_clock and the real lunch
    // block before the controlled start. It is outside the captured walk.
    let time = HOUR * 3600. - DT;
    life.step_with_world(net, fleet, focus, time / 3600., time, DT, &[], &[], None);
    let c = &life.citizens[ID as usize];
    ensure!(
        c.id == ID
            && c.active_block == lunch
            && c.held_prop == HeldPropKind::None
            && life.citizens.len() == population,
        "ordinary clock did not establish the lunch block"
    );
    let c = &mut life.citizens[ID as usize];
    c.pos = focus;
    c.y = start_point[1];
    c.yaw = p.yaw;
    c.speed = 0.;
    c.leg = CitizenLeg::Walking {
        goal,
        purpose: WalkPurpose::ToPlace(req.place),
        route: None,
        step_idx: 0,
        footway: eo_sim::network::NONE,
        arc: 0.,
        dir: 1,
        kerb_wait: None,
        crossing_leg: None,
    };
    ensure!(
        life.follow_citizen(Some(ID)) && life.daily_resident(ID),
        "missing materialized daily resident"
    );
    let day = life
        .venues
        .get(venue)
        .and_then(|v| v.counter.as_ref())
        .context("missing café day")?;
    ensure!(
        day.day == Day::Open
            && day.barista == ID_NONE
            && !life.cafe_active(ID)
            && life.table_meal(ID).is_none()
            && life.resident_balance_cents(ID) == before,
        "changed opening conditions or resident account"
    );
    trace.setup = json!({"hour":HOUR,"lunch_block":lunch,"clock_warmup_ticks":1,
        "population":population,"balance_cents":before,"day":"Open","staff":null,
        "open_day_source":"controlled public room condition during posted hours",
        "slot":seat.slot,"chair_key":chair.key.to_string(),
        "generation":chair.generation,"fixture":fixture(venue,seat.slot).to_string()});
    life.start_spatial_rest_walk(
        ID,
        req.place,
        map.survey.clone(),
        dest.clone(),
        start,
        chair,
        req.seconds,
        req.onward,
    )?;
    Ok(seat.slot)
}

fn walk(
    out: &mut BufWriter<File>,
    trace: &mut Trace,
    life: &mut LifeSim,
    net: &Network,
    p: &Pilot,
    map: &Map,
    dest: &Destination,
    start: u32,
    binding: &Binding,
    req: &Request,
    swing: &mut super::door::Swing,
) -> Result<()> {
    let fleet = Fleet::default();
    let venue = binding.service.venue;
    let initial = life.citizens[ID as usize].clone();
    let slot = start_visit(life, net, &fleet, p, map, dest, start, binding, req, trace)?;
    let fixture_id = fixture(venue, slot);
    let origin = [map.door.centre[0], map.door.centre[2]];
    let mut previous = map.survey.mesh.point(start);
    let mut previous_stage = String::new();
    let mut last_progress = 0;
    let mut previous_yaw = p.yaw;
    let mut previous_grip = false;
    let mut last_passable = false;
    let mut stage_ticks = 0usize;
    let mut seated_ticks = 0usize;
    let limit = p.limit + req.seconds as usize * 60 + 120 * 60;
    for tick in 0..limit {
        let stamp = Instant::now();
        let time = HOUR * 3600. + tick as f64 * DT;
        let radians = swing.present(life, map, venue, DT)?;
        if tick == 0 {
            ensure!(radians == 0., "initial leaf was open");
        }
        let leaf = life
            .interactions
            .door_leaf(venue)
            .context("missing door observation")?;
        let request = life.interactions.door_request(venue).unwrap_or_default();
        let focus = life.citizens[ID as usize].pos;
        life.step_with_world(net, &fleet, focus, time / 3600., time, DT, &[], &[], None);
        let elapsed = stamp.elapsed().as_secs_f64() * 1000.;
        trace.peak_ms = trace.peak_ms.max(elapsed);
        trace.over += usize::from(elapsed > 10.);
        let c = &life.citizens[ID as usize];
        let visit = life.spatial_visit(ID);
        let support = map.ground.sample(c.pos[0], c.pos[1]);
        let pos = life.followed_position().context("lost followed body")?;
        let step = (pos[0] - previous[0]).hypot(pos[2] - previous[2]);
        let turn = (c.yaw - previous_yaw)
            .sin()
            .atan2((c.yaw - previous_yaw).cos())
            .abs();
        let zone = visit
            .as_ref()
            .map(|v| v.zone)
            .or_else(|| support.map(|s| s.zone));
        let (stage, active_slot, dwell, working) = match &c.leg {
            CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(place),
                ..
            } if *place == req.place => ("Walking".to_owned(), None, None, false),
            CitizenLeg::InVenue {
                stage,
                slot_id,
                dwell_s,
                ..
            } => (format!("{stage:?}"), *slot_id, Some(*dwell_s), false),
            CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(place),
                ..
            } if *place == req.onward => ("Onward".to_owned(), None, None, true),
            _ => ("Unexpected".to_owned(), None, None, false),
        };
        let phase = visit
            .as_ref()
            .map_or_else(|| stage.clone(), |v| format!("{:?}", v.phase));
        let mut changes = Vec::new();
        if let Some(v) = &visit {
            for e in v.events {
                changes.push(format!("{e:?}"));
                match *e {
                    Change::Located(id)
                        if id == map.door.id && v.visible.iter().any(|cue| cue.id == id) =>
                    {
                        trace.located.get_or_insert(tick);
                    }
                    Change::Enter(_) => {
                        trace.entered.get_or_insert(tick);
                    }
                    _ => {}
                }
            }
        }
        if stage != previous_stage {
            changes.push(format!("Stage({stage})"));
            stage_ticks = 0;
        }
        stage_ticks += 1;
        let leaving = trace.exit.is_some() || stage == "ExitVenue";
        let latch = life
            .interactions
            .contacts()
            .find(|a| a.venue == venue && is_door_handle(a.id) && a.occupant == Some(ID));
        let grip =
            latch.is_some_and(|a| a.action == Use::Open && a.reserved == Some(ID) && !a.suspended);
        if grip && !previous_grip {
            changes.push("GraspLatch".into());
            if leaving {
                trace.grip_out.get_or_insert(tick);
            } else {
                trace.grip_in.get_or_insert(tick);
            }
        }
        if !grip && previous_grip {
            changes.push("ReleaseLatch".into());
        }
        if leaf.passable() && !last_passable {
            changes.push("Passable".into());
            if leaving {
                trace.pass_out.get_or_insert(tick);
            } else {
                trace.pass_in.get_or_insert(tick);
            }
        }
        if !leaf.passable() && last_passable {
            changes.push("PassageClosed".into());
        }
        let depth = |p: Point| {
            (p[0] - map.door.centre[0]) * map.door.outward[0]
                + (p[2] - map.door.centre[2]) * map.door.outward[1]
        };
        let crossed = leaving && depth(previous) < 0. && depth(pos) >= 0.;
        if crossed {
            trace.crossed_out.get_or_insert(tick);
            changes.push("CrossedOutward".into());
        }
        let chair = life
            .interactions
            .get(fixture_id)
            .context("lost measured seat fixture")?;
        let room = life.venues.get(venue).context("lost rest venue")?;
        let seat = room
            .slots
            .get(slot as usize)
            .context("missing measured seat")?;
        let claim = chair.occupant == Some(ID) && chair.reserved == Some(ID) && seat.occupant == ID;
        let seated = stage == "CafeSeated";
        if stage == "LeisureSeat" && claim {
            trace.arrived.get_or_insert(tick);
        }
        if seated {
            trace.seated.get_or_insert(tick);
            seated_ticks += 1;
        }
        if stage == "CafeStandUp" {
            trace.rise.get_or_insert(tick);
        }
        if stage == "ExitVenue" {
            trace.exit.get_or_insert(tick);
        }
        if working {
            trace.onward = Some(tick);
        }
        let attention = visit.as_ref().and_then(|v| v.attention);
        let remaining = life.remaining_rest_seconds(ID);
        let rich = super::rich::record(life, ID, origin);
        let mut row = json!({
            "tick":tick,"time_s":time,"hour":time/3600.,"pos":pos,"speed":c.speed,
            "yaw":c.yaw,"gait":c.gait,"zone":zone,"phase":phase,"stage":stage,
            "stage_ticks":stage_ticks,"events":changes,"changes":changes,
            "located":visit.as_ref().is_some_and(|v|v.located),
            "door_radians":radians,"door_request":request,"door_passable":leaf.passable(),
            "attention":attention.map(|a|a.cue.at),"attention_id":attention.map(|a|a.cue.id),
            "attention_kind":attention.map(|a|format!("{:?}",a.cue.kind)),
            "reason":attention.map(|a|format!("{:?}",a.reason)),
            "weight":attention.map_or(0.,|a|a.weight),
            "visible":visit.as_ref().map(|v|v.visible.iter().map(|a|a.id).collect::<Vec<_>>()).unwrap_or_default(),
            "pose":{"pos":pos,"yaw":c.yaw,"speed":c.speed,"gait":c.gait},
            "actor_floor_y":c.y,"height_source":if c.y.is_finite() {"body"} else {"followed_ground"},
            "contact":{"fixture":fixture_id.to_string(),"slot":active_slot,"claim":claim,
                "reserved":chair.reserved,"occupant":chair.occupant,"seat_occupant":seat.occupant,
                "latch":latch.map(|h|h.point),"grip":grip,"point":chair.point},
            "resting":life.spatial_resting(ID),"dwell_s":dwell,"remaining_s":remaining,
            "support":support,"balance_cents":life.resident_balance_cents(ID),
            "sim_ms":elapsed,"actual_leg":match &c.leg {
                CitizenLeg::Walking{..}=>"Walking",CitizenLeg::InVenue{..}=>"InVenue",_=>"Unexpected",
            }
        });
        match rich {
            Ok(value) => row["rich"] = value,
            Err(e) => {
                row["rich"] = Value::Null;
                row["error"] = json!(format!("{e:#}"));
                record(out, trace, &row)?;
                return Err(e);
            }
        }
        record(out, trace, &row)?;
        trace.travel += step;
        trace.max_step = trace.max_step.max(step);
        trace.last = Some(pos);
        trace.phase = phase;
        trace.end_zone = zone;
        ensure!(
            c.id == ID
                && c.walker_id == initial.walker_id
                && c.profile.household_id == initial.profile.household_id
                && c.schedule == initial.schedule
                && c.materialized
                && c.held_prop == HeldPropKind::None
                && life.table_meal(ID).is_none()
                && !life.cafe_active(ID)
                && life.resident_balance_cents(ID)
                    == trace.setup["balance_cents"].as_u64().map(|v| v as u32)
                && stage != "Unexpected"
                && step <= 0.08
                && c.speed.is_finite()
                && c.yaw.is_finite(),
            "changed resident, route, item or account at tick {tick}: {stage}"
        );
        ensure!(
            !crossed || leaf.passable(),
            "crossed a closed door at tick {tick}"
        );
        if let Some(v) = &visit {
            ensure!(
                v.actor == binding.owner
                    && v.walker == initial.walker_id
                    && v.place == p.place
                    && v.target == &p.station
                    && v.revision == map.survey.revision
                    && v.cancelled.is_none()
                    && !matches!(v.phase, Phase::Denied | Phase::Unreachable)
                    && v.pose.pos == pos,
                "visit stopped or changed identity at tick {tick}: {}",
                trace.phase
            );
            ensure!(
                v.door_radians.is_some_and(|a| (a - radians).abs() <= 1e-6),
                "stale door at tick {tick}: {:?} vs {radians}",
                v.door_radians
            );
            ensure!(
                support.is_some_and(|s| (s.y - pos[1]).abs() <= 0.02),
                "unsupported position at tick {tick}: {pos:?} on {support:?}"
            );
            ensure!(
                map.survey.solids.clear(previous, pos, p.radius, p.standing),
                "blocked approach at tick {tick} from {previous:?} to {pos:?}"
            );
        }
        if let CitizenLeg::InVenue {
            stage: activity,
            venue_id,
            place_id,
            ..
        } = c.leg
        {
            ensure!(
                venue_id == venue
                    && place_id == req.place
                    && life.spatial_resting(ID)
                    && matches!(
                        activity,
                        VenueStage::LeisureSeat
                            | VenueStage::CafeSitDown
                            | VenueStage::CafeSeated
                            | VenueStage::CafeStandUp
                            | VenueStage::ExitVenue
                    ),
                "unexpected venue leg at tick {tick}"
            );
            if activity != VenueStage::ExitVenue {
                ensure!(
                    claim && active_slot == Some(slot),
                    "lost measured chair claim at tick {tick}"
                );
            } else {
                ensure!(
                    active_slot.is_none()
                        && seat.is_free()
                        && chair.reserved.is_none()
                        && chair.occupant.is_none(),
                    "chair remained held during egress"
                );
            }
        }
        if seated {
            let elapsed = (seated_ticks - 1) as f64 * DT;
            ensure!(
                remaining
                    .is_some_and(|s| (s - (f64::from(req.seconds) - elapsed).max(0.)).abs() < 1e-5),
                "incorrect seated timer at tick {tick}"
            );
        }
        if working {
            let first = trace.seated.context("no seated interval")?;
            let rise = trace.rise.context("no rise")?;
            ensure!(
                trace.located.is_some()
                    && trace.entered.is_some()
                    && trace.grip_in.is_some()
                    && trace.pass_in.is_some()
                    && trace.arrived.is_some()
                    && trace.exit.is_some()
                    && trace.crossed_out.is_some()
                    && !life.spatial_resting(ID)
                    && remaining.is_none()
                    && !claim
                    && seat.is_free()
                    && chair.reserved.is_none()
                    && chair.occupant.is_none()
                    && (rise - first).abs_diff(req.seconds as usize * 60) <= 1
                    && seated_ticks == (rise - first)
                    && support.is_some_and(|s| s.zone == 0),
                "incomplete seated interval or unverified exit"
            );
            return Ok(());
        }
        if step > 1e-6 || turn > 1e-6 || previous_stage != stage || seated || !changes.is_empty() {
            last_progress = tick;
        }
        ensure!(
            tick - last_progress < STALL_TICKS,
            "stalled at tick {tick} in {stage} ({})",
            trace.phase
        );
        previous = pos;
        previous_yaw = c.yaw;
        previous_stage = stage;
        previous_grip = grip;
        last_passable = leaf.passable();
    }
    anyhow::bail!("rest walk exceeded {limit} ticks")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    dir: &Path,
    life: &mut LifeSim,
    net: &Network,
    p: &Pilot,
    map: &Map,
    dest: &Destination,
    start: u32,
    binding: &Binding,
    input: &Path,
    entry: &eo_render::enterable::KitEntry,
) -> Result<()> {
    let req: Request = read(input)?;
    let mut swing = super::door::Swing::new(entry);
    let mut trace = Trace::default();
    let original = life.citizens[ID as usize].clone();
    // Stream frames. A 180-second seated visit does not require keeping
    // thousands of rich poses in memory before saving a partial diagnostic.
    let mut out = BufWriter::new(File::create_new(dir.join("rest-walk.json"))?);
    out.write_all(b"{\"frames\":[")?;
    let result = walk(
        &mut out, &mut trace, life, net, p, map, dest, start, binding, &req, &mut swing,
    );
    let error = result.as_ref().err().map(|e| format!("{e:#}"));
    let status = if result.is_ok() {
        "onward_launched"
    } else {
        "incomplete"
    };
    let stats = json!({
        "phase":trace.phase,"zone":trace.end_zone,"ticks":trace.ticks,
        "located":trace.located,"entered":trace.entered,"arrived":trace.arrived,
        "seated":trace.seated,"rise":trace.rise,"exit":trace.exit,"onward":trace.onward,
        "seated_s":trace.seated.zip(trace.rise).map(|(a,b)|(b-a) as f64*DT),
        "grip_in":trace.grip_in,"grip_out":trace.grip_out,
        "pass_in":trace.pass_in,"pass_out":trace.pass_out,"crossed_out":trace.crossed_out,
        "travel_m":trace.travel,"max_step_m":trace.max_step,"end":trace.last,
        "peak_step_ms":trace.peak_ms,"over_10ms":trace.over,
    });
    let metadata = json!({
        "status":status,"error":error,"fps":60,"seed":life.seed,"id":ID,"walker":original.walker_id,
        "household":original.profile.household_id,"building":p.building,"place":p.place,
        "station":p.station,"landing":map.survey.mesh.point(dest.landing),"face":dest.face,
        "start":map.survey.mesh.point(start),"initial_gait":original.gait,
        "cruise_speed":original.cruise_speed,
        "radius":p.radius,"standing":p.standing,"step":p.step,"extent":p.extent,"budget":SEARCH_BUDGET,
        "stats":stats,"labels":map.labels,"scope":map.survey.scope,"revision":map.survey.revision,
        "title":"Unpaid café rest from a measured public approach","source":req.source,
        "setup":trace.setup,"onward_place":req.onward,"seconds":req.seconds,
        "door_control":"native physical leaf and live latch","hold_open":false,"auto_close":false,
        "door":swing.receipt(),"closed":null,"native_hold_ticks":0,
        "provenance":"One controlled initial condition during the existing lunch block. All motion thereafter is LifeSim.step_with_world at 60 Hz.",
        "handoff":"The trace ends at the onward walking dispatch. No completed return or purchase is claimed.",
        "return_arrived":false
    });
    out.write_all(b"],")?;
    let encoded = serde_json::to_vec(&metadata)?;
    out.write_all(&encoded[1..])?;
    out.flush()?;
    result
}
