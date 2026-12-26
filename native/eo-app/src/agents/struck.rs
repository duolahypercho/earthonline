//! (`--struck-joints`) People whom a car knocked down, drawn as the physics has them: their live
//! pose's bones are turned to the parts of eo-player's `people_joints`, and what they hold goes
//! with the hand.
use eo_agents::feed::WalkerSlot;
use eo_agents::pose_pool::{BipPose, J_L_HAND, J_LEYE, J_R_HAND, J_REYE, LIVE_POSE_JOINTS, live_bind, sample_agent_base_pose, struck};
use eo_agents::{GpuAgent, HERO_FLAG_STRUCK, HERO_MAX_JOINTS, HeroFrameOutput, HeroInstanceData, library::Library};
use eo_player::people_contact::{WalkerPose, WalkerTarget};
use eo_player::people_joints::{Drawn, Figure, JointedPose, Stance};
use eo_sim::output::HeldPropKind;
use glam::{Quat, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Default)]
pub(super) struct StruckPeople {
    pub(super) poses: HashMap<u64, JointedPose>,
    /// A shopping cart stays where it was let go.
    carts: HashMap<u64, GpuAgent>,
}

/// The bones of a hero, as the feed posed them.
fn live_pose(hero: &HeroFrameOutput, inst: &HeroInstanceData, bind: &[[f32; 3]]) -> Option<BipPose> {
    struck::read_skin_rows(hero.live_bones.get(rows(inst))?, bind)
}

fn rows(inst: &HeroInstanceData) -> std::ops::Range<usize> {
    let at = inst.rig_info[0] as usize * HERO_MAX_JOINTS * 3;
    at..at + LIVE_POSE_JOINTS * 3
}

/// (The physics has a glam of its own.)
fn figure(joint: [Vec3; struck::PARTS], end: [Vec3; struck::PARTS]) -> Figure {
    Figure::from_arrays(joint.map(|p| p.to_array()), end.map(|p| p.to_array()))
}

fn hero_of(hero: &HeroFrameOutput, agent: usize) -> Option<usize> {
    hero.instances.iter().position(|i| i.mesh_slice[3] as usize == agent)
}

/// The pose that a person of `agents` is drawn in, for the physics to take over at a car's blow.
pub(super) fn drawn(agents: Arc<Vec<GpuAgent>>, hero: Option<Arc<HeroFrameOutput>>, lib: Arc<Library>) -> Drawn {
    Arc::new(move |target: &WalkerTarget| {
        let at = agents.iter().position(|a| a.model == target.model && a.pos == target.drawn)?;
        let bind = live_bind(&lib, target.model)?;
        let live = hero.as_deref().and_then(|h| live_pose(h, &h.instances[hero_of(h, at)?], bind));
        let pose = live.or_else(|| sample_agent_base_pose(&lib, &agents[at], bind))?;
        let (joint, end) = struck::figure(bind, target.scale);
        let (pelvis, turns) = struck::stance(&pose, target.scale);
        Some((figure(joint, end), Stance::from_arrays(pelvis.to_array(), turns.map(|t| t.to_array()))))
    })
}

impl StruckPeople {
    /// `hero` with the struck people as the physics has them. `agents` are this frame's people,
    /// on their bodies already; `fed` is what the feed built `hero` with.
    pub(super) fn pose(&mut self, hero: &HeroFrameOutput, agents: &mut [GpuAgent], fed: &[GpuAgent], slots: &[WalkerSlot], bodies: &HashMap<u64, WalkerPose>, lib: &Library) -> HeroFrameOutput {
        self.pose_with(hero, agents, fed, slots, |slot, model| bodies.get(&slot.id).filter(|p| super::on_its_body(slot, model, p)).and_then(|_| live_bind(lib, model)))
    }

    fn pose_with<'a>(&mut self, hero: &HeroFrameOutput, agents: &mut [GpuAgent], fed: &[GpuAgent], slots: &[WalkerSlot], bind: impl Fn(&WalkerSlot, u32) -> Option<&'a [[f32; 3]]>) -> HeroFrameOutput {
        let mut out = hero.clone();
        self.carts.retain(|id, _| self.poses.contains_key(id));
        for slot in slots {
            let Some(struck) = self.poses.get(&slot.id) else { continue };
            let Some(&body) = agents.get(slot.index) else { continue };
            if let Some(held) = slot.held.filter(|h| h.kind == HeldPropKind::ShoppingCart)
                && let Some(cart) = agents.get_mut(held.index)
            {
                let left = *self.carts.entry(slot.id).or_insert(*cart);
                cart.pos = Vec3::from(left.pos).lerp(cart.pos.into(), struck.resumed).to_array();
                cart.rot = Quat::from_array(left.rot).slerp(Quat::from_array(cart.rot), struck.resumed).to_array();
            }
            let (Some(i), Some(bind)) = (hero_of(hero, slot.index), bind(slot, body.model)) else { continue };
            let inst = hero.instances[i];
            let Some(live) = live_pose(hero, &inst, bind) else { continue };
            let root = (Vec3::from(body.pos), Quat::from_array(body.rot).normalize(), inst.pos_scale[3]);
            let (pelvis, turns) = struck.stance.to_arrays();
            let pose = struck::pose(&live, bind, root, pelvis.into(), &turns.map(Quat::from_array), struck.resumed);
            let mut bones = Vec::with_capacity(HERO_MAX_JOINTS * 3);
            pose.write_skin_rows(bind, &mut bones);
            let to = rows(&inst);
            let n = to.len();
            out.live_bones[to].copy_from_slice(&bones[..n]);
            out.instances[i].rig_info[3] |= HERO_FLAG_STRUCK;
            // Where their eyes look now, as the feed gives it (pose_pool.rs).
            let eye = root.0 + root.1 * (0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]) * root.2);
            let gaze = root.1 * (pose.dq[J_LEYE] * Vec3::Z + pose.dq[J_REYE] * Vec3::Z);
            out.instances[i].eye_target[..3].copy_from_slice(&(eye + gaze.normalize_or(root.1 * Vec3::Z) * 5.0).to_array());
            // What they hold stays in that hand: it goes where the hand went since the feed.
            if let Some(held) = slot.held.filter(|h| h.live && h.kind != HeldPropKind::ShoppingCart)
                && let (Some(was), Some(prop)) = (fed.get(held.index), agents.get_mut(held.index))
            {
                let hand = if held.kind == HeldPropKind::ShoppingBasket { J_L_HAND } else { J_R_HAND };
                let from = (Vec3::from_slice(&inst.pos_scale), Quat::from_array(inst.rot).normalize());
                let turn = root.1 * pose.dq[hand] * (from.1 * live.dq[hand]).inverse();
                let (old, new) = (from.0 + from.1 * live.pos[hand] * root.2, root.0 + root.1 * pose.pos[hand] * root.2);
                prop.pos = (new + turn * (Vec3::from(was.pos) - old)).to_array();
                prop.rot = (turn * Quat::from_array(was.rot)).normalize().to_array();
            }
        }
        out
    }
}

#[cfg(test)]
mod sheet;

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::feed::HeldSlot;
    use eo_agents::pose_pool::J_HEAD;

    /// Any joints will do here: a chain of points off one line, so that every turn shows.
    fn bind() -> Vec<[f32; 3]> {
        (0..LIVE_POSE_JOINTS).map(|k| [0.01 * k as f32, 1.0 + 0.02 * (k % 7) as f32, 0.005 * (k % 5) as f32]).collect()
    }

    fn agent(pos: [f32; 3], rot: Quat) -> GpuAgent {
        GpuAgent { pos, model: 4, rot: rot.to_array(), scale: 0.95, ..bytemuck::Zeroable::zeroed() }
    }

    /// One person with something in the right hand, posed live.
    fn scene(kind: HeldPropKind) -> (Vec<[f32; 3]>, HeroFrameOutput, Vec<GpuAgent>, WalkerSlot) {
        let bind = bind();
        let mut live = BipPose::bind(&bind);
        live.rotate_subtree(J_R_HAND, Quat::from_rotation_z(0.7));
        let body = agent([20.0, 3.0, -8.0], Quat::from_rotation_y(0.4));
        let mut inst: HeroInstanceData = bytemuck::Zeroable::zeroed();
        inst.pos_scale = [20.0, 3.0, -8.0, 0.95];
        inst.rot = body.rot;
        inst.mesh_slice[3] = 1;
        let mut hero = HeroFrameOutput { instances: vec![inst], ..Default::default() };
        live.write_skin_rows(&bind, &mut hero.live_bones);
        let prop = agent([20.4, 3.9, -7.8], Quat::from_rotation_x(0.2));
        let slot = WalkerSlot { id: 9, index: 1, held: Some(HeldSlot { index: 2, kind, live: true }), action: None, feet: [20.0, 3.0, -8.0], style: 0, phase: 0.0, stride_m: 1.4 };
        (bind, hero, vec![agent([0.0; 3], Quat::IDENTITY), body, prop], slot)
    }

    /// Where a prop is in the hand that holds it.
    fn in_hand(hero: &HeroFrameOutput, body: &GpuAgent, prop: &GpuAgent, bind: &[[f32; 3]]) -> (Vec3, Quat) {
        let pose = live_pose(hero, &hero.instances[0], bind).unwrap();
        let turn = Quat::from_array(body.rot) * pose.dq[J_R_HAND];
        let hand = Vec3::from(body.pos) + Quat::from_array(body.rot) * pose.pos[J_R_HAND] * body.scale;
        (turn.inverse() * (Vec3::from(prop.pos) - hand), turn.inverse() * Quat::from_array(prop.rot))
    }

    #[test]
    fn a_struck_person_is_drawn_part_by_part_with_what_they_hold() {
        let (bind, hero, fed, slot) = scene(HeldPropKind::CoffeeCup);
        let live = live_pose(&hero, &hero.instances[0], &bind).unwrap();
        let before = in_hand(&hero, &fed[1], &fed[2], &bind);
        // They lie 6 m farther on, on their back, the head turned.
        let root = (Vec3::new(20.0, 3.1, -2.0), Quat::from_rotation_y(0.4) * Quat::from_rotation_x(-1.5));
        let (pelvis, turns) = struck::stance(&live, 0.95);
        let mut turns = turns.map(|t| root.1 * t);
        turns[2] *= Quat::from_rotation_y(0.8);
        turns[6] *= Quat::from_rotation_x(-0.9);
        let mut people = StruckPeople::default();
        people.poses.insert(9, JointedPose { stance: Stance::from_arrays((root.0 + root.1 * pelvis).to_array(), turns.map(|t| t.to_array())), resumed: 0.0 });
        let mut now = fed.clone();
        (now[1].pos, now[1].rot) = (root.0.to_array(), root.1.to_array());
        let drawn = people.pose_with(&hero, &mut now, &fed, &[slot], |_, _| Some(&bind));
        let pose = live_pose(&drawn, &drawn.instances[0], &bind).unwrap();
        assert!((pose.dq[J_HEAD].angle_between(live.dq[J_HEAD]) - 0.8).abs() < 1e-3);
        let after = in_hand(&drawn, &now[1], &now[2], &bind);
        assert!((before.0 - after.0).length() < 2e-3 && before.1.angle_between(after.1) < 2e-3, "{before:?} {after:?}");
        assert!((Vec3::from(now[2].pos) - Vec3::from(fed[2].pos)).length() > 3.0, "it went with them");
        assert_ne!(drawn.instances[0].rig_info[3] & HERO_FLAG_STRUCK, 0);
        // Nobody struck: the feed's frame, bit for bit.
        people.poses.clear();
        let same = people.pose_with(&hero, &mut now, &fed, &[slot], |_, _| Some(&bind));
        assert_eq!((same.live_bones, bytemuck::cast_slice::<_, u8>(&same.instances).to_vec()), (hero.live_bones.clone(), bytemuck::cast_slice::<_, u8>(&hero.instances).to_vec()));
    }

    /// With no live slot nothing changes: `apply_walker_poses` has tilted them in one piece.
    #[test]
    fn a_struck_person_with_no_live_slot_stays_in_one_piece_and_leaves_their_cart() {
        let (bind, _, fed, slot) = scene(HeldPropKind::ShoppingCart);
        let mut people = StruckPeople::default();
        let stance = Stance::from_arrays([0.0, 1.0, 0.0], [[0.0, 0.0, 0.0, 1.0]; struck::PARTS]);
        people.poses.insert(9, JointedPose { stance, resumed: 0.0 });
        let none = HeroFrameOutput::default();
        let mut now = fed.clone();
        people.pose_with(&none, &mut now, &fed, &[slot], |_, _| Some(&bind));
        now[1].pos = [26.0, 3.0, -8.0];
        now[2].pos = [26.4, 3.9, -7.8];
        let drawn = people.pose_with(&none, &mut now, &fed, &[slot], |_, _| Some(&bind));
        assert!(drawn.instances.is_empty() && now[1].pos == [26.0, 3.0, -8.0]);
        assert_eq!(now[2].pos, fed[2].pos, "the cart stands where it was");
    }
}
