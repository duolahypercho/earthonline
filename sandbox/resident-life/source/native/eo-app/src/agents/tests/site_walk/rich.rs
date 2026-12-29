//! Shared by the native site trace and its offline CPU pose consumer. Only
//! the empty-handed measured walk, latch and chair are admitted here.
use anyhow::{Context, Result, ensure};
use eo_sim::{
    LifeSim,
    interaction::{HandAction, HandTarget, InteractionPose, MeasuredChair, SeatSupport, SeatTarget, Use},
    output::{
        AgentBuffer, CarAccessPhase, ExpressionIntent, HeldPropKind, NpcActionCue, NpcActivityHint,
        NpcBodyKind, NpcReactionKind, NpcRichState, SocialState,
    },
    spatial::Locomotion,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

fn field<T: DeserializeOwned>(row: &Value, name: &str) -> Result<T> {
    let item = row.get(name).with_context(|| format!("missing rich field {name}"))?;
    serde_json::from_value(item.clone()).with_context(|| format!("invalid rich field {name}"))
}

fn contact(life: &LifeSim, r: &NpcRichState, origin: [f64; 2]) -> Result<Value> {
    let Some(p) = r.interaction else { return Ok(Value::Null) };
    ensure!(InteractionPose {
        hand: None, seat: None, measured_chair: None, seat_stance: None, table: None,
        look_at: None, fatigue: 0., sociability: 0., age_years: 0., ..p
    } == InteractionPose::default(), "unsupported additional contact or carried item");
    let local = |q: [f64; 3]| [
        (q[0] - origin[0]) as f32, q[1] as f32, (q[2] - origin[1]) as f32,
    ];
    if let Some(h) = p.hand {
        let latch = life.interactions.get(h.object_id).context("missing live latch")?;
        ensure!(matches!(h.action, HandAction::Reach | HandAction::Grip)
            && latch.action == Use::Open && latch.occupant == Some(r.citizen_id)
            && latch.reserved == Some(r.citizen_id) && !latch.suspended
            && h.point == local(latch.point) && p.look_at == Some(h.point)
            && p.seat.is_none(), "hand target is not the resident's live latch");
    }
    if let Some(chair) = p.measured_chair {
        let room = life.venues.get(chair.venue).context("missing chair room")?;
        let (identity, pan) = room.measured_pan(chair.slot).context("missing chair pan")?;
        let s = room.slots.get(chair.slot as usize).context("missing chair slot")?;
        let mark = room.chair_aisle(chair.slot).context("missing chair aisle")?.0;
        ensure!(identity == chair && s.occupant == r.citizen_id
            && p.seat.is_none_or(|seat| seat.support == SeatSupport::Chair(chair.key)
                && seat.point == local(pan) && seat.yaw == s.heading as f32
                && p.seat_stance == Some(local(mark)) && r.interior_y == room.floor_y as f32),
            "changed measured chair or support");
    } else {
        ensure!(p.seat.is_none() && p.seat_stance.is_none(), "seat without a measured claim");
    }
    Ok(json!({
        "hand": p.hand.map(|h| json!({
            "point": h.point, "normal": h.normal, "up": h.up, "left": h.left,
            "radius_m": h.radius_m, "action": format!("{:?}",h.action),
            "weight": h.weight, "object_id": h.object_id.to_string()
        })),
        "measured_chair": p.measured_chair.map(|c| json!({
            "venue":c.venue, "slot":c.slot, "key":c.key.to_string(), "generation":c.generation
        })),
        "seat": p.seat.map(|s| json!({"point":s.point, "yaw":s.yaw, "weight":s.weight})),
        "seat_stance": p.seat_stance, "table":p.table, "look_at":p.look_at,
        "person":[p.fatigue,p.sociability,p.age_years]
    }))
}

pub(super) fn record(life: &LifeSim, id: u32, origin: [f64; 2]) -> Result<Value> {
    ensure!(origin.into_iter().all(f64::is_finite), "invalid output origin");
    let c = life.citizens.iter().find(|c| c.id == id).context("unknown resident")?;
    let mut output = AgentBuffer::default();
    life.write_output(&mut output, origin);
    let mut rows = output.npc_rich.iter().filter(|r| r.citizen_id == id && r.walker_id == c.walker_id);
    let r = rows.next().context("native rich state unavailable")?;
    let mut walkers = output.walkers.iter().filter(|w| w.id == r.walker_id);
    let w = walkers.next().context("native walker unavailable")?;
    ensure!(rows.next().is_none() && walkers.next().is_none(), "duplicate resident output");
    ensure!(r.body_kind == NpcBodyKind::Adult && r.dog.is_none()
        && r.car_access == CarAccessPhase::None && r.held_prop == HeldPropKind::None
        && r.set_down.iter().all(|p| p.is_nan()) && r.behavior.action_cue == NpcActionCue::None,
        "unsupported prop, vehicle, animal or story during measured visit");
    let e = r.expression;
    let b = r.behavior;
    Ok(json!({
        "version":1, "id":id, "walker":w.id, "origin":origin,
        "pos":w.pos, "yaw":w.heading, "speed":w.speed, "gait":w.anim,
        "hint":format!("{:?}",r.activity_hint), "progress":r.hint_progress,
        "interior_y":r.interior_y, "visibility":r.visibility,
        "avatar_override":r.avatar_override, "hero_candidate":r.hero_candidate,
        "vehicle_id":r.vehicle_id, "audio_events":r.audio_events, "held_prop":"None",
        "look_at":r.look_at, "look_at_weight":r.look_at_weight,
        "mood":[r.valence,r.arousal,r.anger,r.stress],
        "expression":[e.smile,e.anger,e.sneer,e.surprise,e.sadness,e.speaking,e.flush,e.stare_lock],
        "social":[r.social_state as u8,r.social_partner],
        "reaction":b.reaction as u8,
        "posture":[b.exertion,b.posture_hunch,b.tension,b.startle,b.glance_back,b.sidestep_bias],
        "alert":[b.alert_target,b.alert_weight], "future":b.future_offsets_xz,
        "speech":[b.is_speaking,b.speaking_emphasis,b.listening_nod,b.conversation_partner_pos],
        "drives":[b.rain_wetness,b.sweat_exertion,b.fear_terror,b.shove_pain,b.mouth_open_ao],
        "unhoused":b.is_unhoused, "interaction":contact(life,r,origin)?
    }))
}

fn optional_point(p: [Option<f32>; 3]) -> [f32; 3] {
    p.map(|x| x.unwrap_or(f32::NAN))
}

fn variant<T: Copy>(value: u8, options: &[T]) -> Result<T> {
    options.get(usize::from(value)).copied().context("unknown native cue")
}

fn decode_contact(row: &Value, rebase: impl Fn([f32; 3]) -> [f32; 3]) -> Result<Option<InteractionPose>> {
    if row.is_null() { return Ok(None) }
    let [fatigue, sociability, age_years] = field(row,"person")?;
    let mut p = InteractionPose {
        fatigue, sociability, age_years,
        look_at: field::<Option<[f32; 3]>>(row,"look_at")?.map(&rebase),
        seat_stance: field::<Option<[f32; 3]>>(row,"seat_stance")?.map(&rebase),
        table: field(row,"table")?, ..Default::default()
    };
    if let Some(t) = &mut p.table {
        t.center = rebase(t.center);
        ensure!(t.valid(), "invalid table slab");
    }
    let hand = row.get("hand").context("missing hand channel")?;
    if !hand.is_null() {
        let h = HandTarget {
            point:rebase(field(hand,"point")?), normal:field(hand,"normal")?, up:field(hand,"up")?,
            left:field(hand,"left")?, radius_m:field(hand,"radius_m")?, weight:field(hand,"weight")?,
            object_id:field::<String>(hand,"object_id")?.parse()?,
            action:match hand["action"].as_str() {
                Some("Reach") => HandAction::Reach,
                Some("Grip") => HandAction::Grip,
                _ => anyhow::bail!("unsupported hand action"),
            }
        };
        ensure!(h.point.iter().chain(&h.normal).chain(&h.up).all(|v| v.is_finite())
            && (0. ..=1.).contains(&h.weight) && (0.01..=0.08).contains(&h.radius_m)
            && p.look_at == Some(h.point), "invalid latch pose");
        p.hand = Some(h);
    }
    let chair = row.get("measured_chair").context("missing chair channel")?;
    if !chair.is_null() {
        let identity = MeasuredChair {
            venue:field(chair,"venue")?, slot:field(chair,"slot")?,
            key:field::<String>(chair,"key")?.parse()?, generation:field(chair,"generation")?,
        };
        ensure!(identity.key != 0 && identity.generation != 0, "unidentified measured chair");
        p.measured_chair = Some(identity);
    }
    let seat = row.get("seat").context("missing seat channel")?;
    if !seat.is_null() {
        let chair = p.measured_chair.context("seat without chair identity")?;
        let s = SeatTarget {
            point:rebase(field(seat,"point")?), yaw:field(seat,"yaw")?,
            weight:field(seat,"weight")?, support:SeatSupport::Chair(chair.key),
        };
        let mark = p.seat_stance.context("missing standing mark")?;
        ensure!(p.hand.is_none() && s.point.iter().chain(&mark).all(|x| x.is_finite())
            && s.yaw.is_finite() && s.weight > 0. && s.weight <= 1.
            && (s.point[1] - mark[1] - 0.46).abs() < 0.0001,
            "invalid measured chair pose");
        p.seat = Some(s);
    } else {
        ensure!(p.seat_stance.is_none(), "orphaned chair stance");
    }
    Ok(Some(p))
}

/// Rebase regional XZ only. The feed's height and the absolute partner
/// position are unchanged. Check the native walker against the same tick
/// of the trajectory before accepting any contact.
pub(super) fn restore(row: &Value, origin: [f64; 2], pose: Locomotion) -> Result<NpcRichState> {
    ensure!(row["version"] == 1 && row["held_prop"] == "None", "unsupported rich replay");
    let source: [f64; 2] = field(row,"origin")?;
    ensure!(source.iter().all(|p| p.is_finite()), "invalid native output origin");
    let rebase = |mut q:[f32;3]| {
        q[0] = (f64::from(q[0]) + (source[0] - origin[0])) as f32;
        q[2] = (f64::from(q[2]) + (source[1] - origin[1])) as f32;
        q
    };
    let pos: [f32; 3] = field(row,"pos")?;
    // The outdoor walker emits a zero Y sentinel while its followed pose
    // retains terrain height. Only an explicit null interior_y permits it.
    let outdoor = row.get("interior_y").is_some_and(Value::is_null);
    ensure!(pose.pos[1].is_finite(), "missing measured walk height");
    let y = if outdoor { 0. } else { pose.pos[1] as f32 };
    let expected = [(pose.pos[0]-source[0]) as f32, y, (pose.pos[2]-source[1]) as f32];
    ensure!(pos == expected && field::<f32>(row,"speed")? == pose.speed as f32
        && field::<f32>(row,"yaw")? == pose.yaw as f32
        && field::<f32>(row,"gait")? == (pose.gait % std::f64::consts::TAU) as f32,
        "rich output from a different motion tick");
    let mut r = NpcRichState {
        citizen_id:field(row,"id")?, walker_id:field(row,"walker")?,
        avatar_override:field(row,"avatar_override")?, hero_candidate:field(row,"hero_candidate")?,
        vehicle_id:field(row,"vehicle_id")?, audio_events:field(row,"audio_events")?,
        visibility:field(row,"visibility")?,
        interior_y:field::<Option<f32>>(row,"interior_y")?.unwrap_or(f32::NAN),
        hint_progress:field::<Option<f32>>(row,"progress")?.unwrap_or(f32::NAN),
        look_at:rebase(optional_point(field(row,"look_at")?)),
        look_at_weight:field(row,"look_at_weight")?,
        interaction:decode_contact(row.get("interaction").context("missing interaction channel")?, rebase)?,
        activity_hint:match row["hint"].as_str() {
            Some("Walk") => NpcActivityHint::Walk,
            Some("Idle") => NpcActivityHint::Idle,
            Some("SitDown") => NpcActivityHint::SitDown,
            Some("SitCafe") => NpcActivityHint::SitCafe,
            Some("StandUp") => NpcActivityHint::StandUp,
            Some("WalkRushed") => NpcActivityHint::WalkRushed,
            Some("WalkAngry") => NpcActivityHint::WalkAngry,
            Some("RunPanic") => NpcActivityHint::RunPanic,
            Some("OpenDoor") => NpcActivityHint::OpenDoor,
            Some("Study") => NpcActivityHint::Study,
            _ => anyhow::bail!("unsupported native activity"),
        },
        ..Default::default()
    };
    ensure!(r.visibility == 1. && (0. ..=1.).contains(&r.look_at_weight)
        && (r.hint_progress.is_nan() || (0. ..=1.).contains(&r.hint_progress))
        && (r.interior_y.is_nan() || r.interior_y == pos[1]), "invalid rich height or motion");
    [r.valence,r.arousal,r.anger,r.stress] = field::<[f32;4]>(row,"mood")?;
    let (smile,anger,sneer,surprise,sadness,speaking,flush,stare_lock) = field(row,"expression")?;
    r.expression = ExpressionIntent { smile,anger,sneer,surprise,sadness,speaking,flush,stare_lock };
    let (social,partner) = field(row,"social")?;
    r.social_partner = partner;
    use SocialState::*;
    r.social_state = variant(social, &[None,Greeting,ChatTalk,ChatListen,Laugh,Glare,ColdAvoid,
        ArgueTalk,ArgueListen,StormOff,BystanderLook,PanicFlee,ConfrontThief])?;
    let b = &mut r.behavior;
    use NpcReactionKind as Reaction;
    b.reaction = variant(field(row,"reaction")?, &[Reaction::None,Reaction::WarmGreet,Reaction::BriefNod,
        Reaction::IgnoreRushed,Reaction::WarySidestep,Reaction::CrossStreetAvoid,Reaction::VerbalSnap,
        Reaction::PauseInspectOrFilm,Reaction::ConfrontOrFlee,Reaction::RainShelter])?;
    [b.exertion,b.posture_hunch,b.tension,b.startle,b.glance_back,b.sidestep_bias] =
        field::<[f32;6]>(row,"posture")?;
    let (target,weight) = field(row,"alert")?;
    b.alert_target = rebase(optional_point(target));
    b.alert_weight = weight;
    b.future_offsets_xz = field::<[[Option<f32>;2];3]>(row,"future")?
        .map(|pair| pair.map(|x| x.unwrap_or(f32::NAN)));
    let (speaking,emphasis,nod,partner) = field::<(bool,f32,f32,[Option<f64>;3])>(row,"speech")?;
    b.is_speaking = speaking;
    b.speaking_emphasis = emphasis;
    b.listening_nod = nod;
    b.conversation_partner_pos = partner.map(|x| x.unwrap_or(f64::NAN));
    [b.rain_wetness,b.sweat_exertion,b.fear_terror,b.shove_pain,b.mouth_open_ao] =
        field::<[f32;5]>(row,"drives")?;
    b.is_unhoused = field(row,"unhoused")?;
    Ok(r)
}
