//! Offline, one-resident equivalent of the feed's service attachments.
//! The same solved instances go to the picture and the measurement log.
use super::*;
use crate::pose_pool::EvaluatedHero;
use eo_sim::interaction::{Use, belonging};
use eo_sim::output::{NpcRichState, WorldCup};

/// The evaluator finishes inserting the phone before clearing its return pose.
pub fn phone_in_pocket(hero: &EvaluatedHero) -> bool {
    hero.phone_in_pocket
}

/// Prepare once, before submitting the actor's request to the live pose pool.
pub fn prepare(lib: &Library, rich: &NpcRichState) -> NpcRichState {
    supported_pose(lib, rich).unwrap_or(*rich)
}

#[derive(serde::Serialize)]
pub struct Attachment {
    #[serde(skip)]
    pub agent: GpuAgent,
    pub model: u32,
    pub position: [f32;3],
    pub rotation: [f32;4],
    pub kind: String,
    pub channel: &'static str,
    pub object: Option<u64>,
    pub hand: Option<&'static str>,
    pub wrist_world: Option<[f32;3]>,
    pub solved_origin: bool,
    pub grip_origin_weight: Option<f32>,
    pub wrist_distance_m: Option<f32>,
}

impl Attachment {
    fn new(agent: GpuAgent, kind: HeldPropKind, channel: &'static str, object: Option<u64>,
        hand: Option<&'static str>, solved: bool, hands: &LiveHands) -> Self {
        let wrist = hand.map(|side| if side == "left" { hands.left.wrist } else { hands.right.wrist });
        Self {
            agent, model:agent.model, position:agent.pos, rotation:agent.rot, kind:format!("{kind:?}"),
            channel, object, hand, wrist_world:wrist.map(|p|p.to_array()), solved_origin:solved,
            grip_origin_weight:None, wrist_distance_m:wrist.map(|p|p.distance(Vec3::from(agent.pos))),
        }
    }
}

/// Emit one supported cup without looking up an actor. The offset converts
/// region coordinates into the destination frame. A regional replay passes
/// zero. Unlike a hand socket, the reported yaw already faces the lid.
pub fn world_cup(lib: &Library, cup: &WorldCup, origin: [f64; 2]) -> Option<Attachment> {
    if !cup.yaw.is_finite() || !origin.into_iter().all(f64::is_finite) {
        return None;
    }
    let mut agent = cup_at(lib, cup.point, origin, 0., u32::MAX)?;
    if !Vec3::from(agent.pos).is_finite() {
        return None;
    }
    agent.rot = Quat::from_rotation_y(cup.yaw).to_array();
    Some(Attachment {
        agent, model: agent.model, position: agent.pos, rotation: agent.rot,
        kind: "CoffeeCup".into(), channel: "world_cup", object: Some(cup.id),
        hand: None, wrist_world: None, solved_origin: false,
        grip_origin_weight: None, wrist_distance_m: None,
    })
}

/// Match the former service target, not every drink belonging to the same
/// guest. A new order can reuse the service object at a different location.
pub(crate) fn supersedes(cups: &[WorldCup], rich: &NpcRichState, point: [f32; 3]) -> bool {
    if cups.is_empty() {
        return false;
    }
    let pose = rich.interaction.unwrap_or_default();
    cups.iter().any(|cup| {
        cup.point == point && (cup.guest == rich.citizen_id
            || pose.pickup_lid.is_some_and(|(id, _)| id == cup.object)
            || [pose.hand, pose.carry].into_iter().flatten().any(|h| h.object_id == cup.object))
    })
}

/// Emit only published props. A paired second cup is independent of the
/// primary's pickup, and a fixture grip never creates a drink by itself.
pub fn emit(lib: &Library, npc: &GpuAgent, rich: &NpcRichState, hero: &EvaluatedHero,
    yaw: f32, origin: [f64;2]) -> Result<Vec<Attachment>> {
    emit_with_world_cups(lib, npc, rich, hero, yaw, origin, &[])
}

/// For a replay drawing a shared list, suppress an obsolete supported
/// attachment at the transfer boundary. Emit the world list once per frame.
pub fn emit_with_world_cups(lib: &Library, npc: &GpuAgent, rich: &NpcRichState, hero: &EvaluatedHero,
    yaw: f32, origin: [f64;2], cups: &[WorldCup]) -> Result<Vec<Attachment>> {
    let mut items = Vec::new();
    let hands = hero.live_hands();
    let pose = rich.interaction.unwrap_or_default();
    let bag = pose.bag.map(|b| b.on_drawn_floor(rich.interior_y, npc.pos[1]));
    let side = |left| if left { "left" } else { "right" };
    if let Some(target) = bag {
        let prop = emit_bag(lib, npc, Some(&hands), target, origin, hero.bag_hook)
            .context("missing native bag")?;
        items.push(Attachment::new(prop, target.kind, "bag", Some(target.hand.object_id),
            Some(side(target.hand.left)), hero.bag_hook.is_some(), &hands));
    }
    if let Some(cart) = pose.cart {
        let prop = emit_cart(lib, npc, cart, origin).context("missing native cart")?;
        items.push(Attachment::new(prop, HeldPropKind::ShoppingCart, "cart", None, None, false, &hands));
    }
    if !supersedes(cups, rich, rich.set_down)
        && let Some(mut cup) = set_down_cup(lib, rich, origin, yaw, npc.color)
    {
        if let Some(point) = hero.placed_cup { cup.pos = point.to_array(); }
        let id = pose.hand.filter(|h|h.point == rich.set_down).map(|h|h.object_id);
        items.push(Attachment::new(cup, HeldPropKind::CoffeeCup, "support", id, None,
            hero.placed_cup.is_some(), &hands));
    }
    if pose.paired_cups {
        let target = pose.carry.context("paired cup without target")?;
        let carrying = target.action == eo_sim::interaction::HandAction::Carry;
        if carrying || !supersedes(cups, rich, target.point) {
            let mut cup = cup_at(lib, target.point, origin, yaw, npc.color).context("missing paired cup")?;
            if let Some(point) = hero.second_cup { cup.pos = point.to_array(); }
            let hand = carrying.then(|| side(target.left));
            items.push(Attachment::new(cup, HeldPropKind::CoffeeCup, "second", Some(target.object_id),
                hand, hero.second_cup.is_some(), &hands));
        }
    }
    // Match the live feed: releasing a reading target starts the return
    // arc. The final palm still owns the handset until pocket insertion.
    let returning = rich.held_prop == HeldPropKind::None
        && hero.carry_origin.is_some_and(|g| g.kind == HeldPropKind::Phone && g.object_frame.is_some());
    let kind = if returning { HeldPropKind::Phone } else { rich.held_prop };
    if kind != HeldPropKind::None && !bag.is_some_and(|b| b.kind == kind)
        && !(kind == HeldPropKind::ShoppingCart && pose.cart.is_some())
        && !(kind == HeldPropKind::Phone && hero.phone_in_pocket)
    {
        let (prop, emission) = emit_with_grip_receipt(lib, npc, kind, Some(&hands),
            npc.pos[1], hero.carry_origin).context("missing held prop")?;
        let target = if pose.paired_cups { pose.hand } else { pose.carry.or(pose.hand) };
        let id = if returning {
            Some(belonging(rich.citizen_id, Use::Read))
        } else {
            target.filter(|h| emission.is_some_and(|e| e.hand == side(h.left))).map(|h| h.object_id)
        };
        let solved = hero.carry_origin.is_some_and(|g| g.kind == kind && g.object_frame.is_some());
        let mut item = Attachment::new(prop, kind, "held", id, emission.map(|e|e.hand), solved, &hands);
        item.grip_origin_weight = emission.and_then(|e|e.origin_weight);
        items.push(item);
    }
    anyhow::ensure!(items.iter().all(|p| Vec3::from(p.position).is_finite()
        && Quat::from_array(p.rotation).is_finite()), "invalid service attachment");
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::interaction::{InteractionPose, SeatTarget};

    #[test]
    fn world_cup_uses_lid_yaw_without_a_hand_or_actor() {
        let mut lib = Library::default();
        let mut cup = WorldCup {
            id: 100, guest: 8, serial: 2, object: 900, item: eo_sim::cafe::MenuItem::Espresso,
            point: [0.125, 0.81, -0.375], yaw: -0.75,
        };
        assert!(world_cup(&lib, &cup, [0.; 2]).is_none());
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; HANDHELD_PROP_COUNT];
        lib.meta.handheld_prop_models[prop_slot(HeldPropKind::CoffeeCup).unwrap()] = 43;
        let item = world_cup(&lib, &cup, [7., 8.]).unwrap();
        assert_eq!(item.object, Some(cup.id));
        assert_eq!(item.position, [7.125, 0.81, 7.625]);
        assert_eq!(item.rotation, Quat::from_rotation_y(cup.yaw).to_array());
        assert_eq!(item.agent.color, u32::MAX);
        assert_eq!(item.hand, None);
        let mut rich = NpcRichState { citizen_id: cup.guest, set_down: cup.point, ..Default::default() };
        assert!(supersedes(&[cup], &rich, rich.set_down));
        rich.set_down[0] += 0.1;
        assert!(!supersedes(&[cup], &rich, rich.set_down));
        cup.yaw = f32::INFINITY;
        assert!(world_cup(&lib, &cup, [0.; 2]).is_none());
    }

    #[test]
    fn replay_keeps_one_phone_until_insertion_and_preserves_a_real_cup() {
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; HANDHELD_PROP_COUNT];
        lib.meta.handheld_prop_models[prop_slot(HeldPropKind::Phone).unwrap()] = 42;
        lib.meta.handheld_prop_models[prop_slot(HeldPropKind::CoffeeCup).unwrap()] = 43;
        let actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let socket = HandSocketWorld {
            wrist: Vec3::new(-0.15, 1., 0.25), fingers: Vec3::Y,
            palm_normal: Vec3::X, lateral: Vec3::Z,
        };
        let mut hero = EvaluatedHero {
            instance: Default::default(), facial: Default::default(),
            left_hand: socket, right_hand: socket, bag_hook: None,
            carry_origin: Some(GripContact {
                kind: HeldPropKind::Phone, position: Vec3::new(-0.10, 0.93, 0.2),
                handoff: None, transition_settled: false, transition_candidate: None,
                object_frame: Some((true, Quat::IDENTITY)),
            }),
            phone_in_pocket: false, placed_cup: None, second_cup: None,
            pelvis_world: Vec3::ZERO, dna: None,
        };
        let mut rich = NpcRichState { citizen_id: 7, ..Default::default() };
        for seated in [false, true] {
            rich.interaction = seated.then(|| InteractionPose {
                seat: Some(SeatTarget { weight: 1., ..Default::default() }),
                ..Default::default()
            });
            for has_cup in [false, true] {
                rich.set_down = if has_cup { [0.6, 0.8, 0.2] } else { [f32::NAN; 3] };
                hero.phone_in_pocket = false;
                let items = emit(&lib, &actor, &rich, &hero, 0., [0.; 2]).unwrap();
                assert_eq!(items.len(), 1 + usize::from(has_cup));
                let phone = items.last().unwrap();
                assert_eq!(phone.model, 42);
                assert_eq!(phone.object, Some(belonging(7, Use::Read)));
                assert_eq!(phone.hand, Some("right"));
                assert!(phone.solved_origin);
                assert_eq!(phone.position, hero.carry_origin.unwrap().position.to_array());
                hero.phone_in_pocket = true;
                let after = emit(&lib, &actor, &rich, &hero, 0., [0.; 2]).unwrap();
                assert_eq!(after.len(), usize::from(has_cup));
                if has_cup {
                    assert_eq!(after[0].model, 43);
                    assert_eq!(after[0].position, rich.set_down);
                }
            }
        }
    }
}
