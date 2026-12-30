//! (`--car-openings`) The body stays out of the open door and the jamb behind it: the trunk gives
//! a little and each arm moves by the shortest way ([`Give`]). What it gives is worked out along
//! the whole way in when that starts, evened out over time and then played ([`even`]), so
//! that nothing jumps. The door is the car's own leaf, read from its model once per body.

use super::transfer_pose::{feet_along, slide_hips, Grip};
use crate::library::Library;
use crate::pose_pool::{self as pp, BipPose};
use crate::vehicle_rig::Model;
use glam::{Affine3A, Quat, Vec3};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// One cell of the leaf, over height and length.
const CELL: f32 = 0.03;
/// Air kept round the body.
pub const AIR: f32 = 0.02;
/// The most the trunk gives: a slide over planted feet and a turn of the chest.
const SHIFT_M: f32 = 0.09;
const TURN_RAD: f32 = 0.35;
const LEAN_RAD: f32 = 0.16;
/// A shoulder drawn back or up on its collar bone, and an elbow turned about its arm, at most.
const SHRUG_RAD: f32 = 0.45;
const SWING_RAD: f32 = 1.4;
/// How far a free wrist comes in all.
const REACH_IN_M: f32 = 0.28;
/// The jamb: from this far to this far inside the outer skin, at the leaf's rear edge.
const JAMB_IN: f32 = 0.1;
const JAMB_OUT: f32 = 0.04;

/// A door leaf's inner and outer skin (mirror left out) by height and length, body space, `x`
/// counted outward.
#[derive(Debug)]
pub struct Leaf {
    y0: i32,
    z0: i32,
    ny: i32,
    nz: i32,
    /// (inner, outer); an empty cell's inner is infinite.
    cells: Vec<(f32, f32)>,
    /// Per height row: the outer skin along the rearmost strip and that edge's z.
    rear: Vec<Option<(f32, f32)>>,
    /// The innermost of the inner skin.
    least: f32,
}

impl Leaf {
    /// `node` and all under it of `model`; `side`: +1 the car's left door, -1 its right.
    pub fn of(model: &Model, node: &str, side: f32) -> Option<Self> {
        let top = model.nodes.iter().position(|n| n.name == node)?;
        let leaf = |mut n: usize| {
            let mut under = false;
            loop {
                if model.nodes[n].name.contains("Mirror") { return false; }
                under |= n == top;
                match model.nodes[n].parent { Some(up) => n = up, None => return under }
            }
        };
        let mut found = std::collections::HashMap::new();
        for prim in model.prims.iter().filter(|prim| leaf(prim.node)) {
            for tri in prim.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|i| prim.positions[tri[i] as usize]);
                let steps = (a.distance(b).max(b.distance(c)).max(c.distance(a)) / (CELL * 0.5)).ceil().max(1.0) as usize;
                for i in 0..=steps {
                    for j in 0..=steps - i {
                        let q = a + (b - a) * (i as f32 / steps as f32) + (c - a) * (j as f32 / steps as f32);
                        let key = ((q.y / CELL).floor() as i32, (q.z / CELL).floor() as i32);
                        let span = found.entry(key).or_insert((q.x * side, q.x * side));
                        *span = (span.0.min(q.x * side), span.1.max(q.x * side));
                    }
                }
            }
        }
        let (y0, y1) = (found.keys().map(|k| k.0).min()?, found.keys().map(|k| k.0).max()?);
        let (z0, z1) = (found.keys().map(|k| k.1).min()?, found.keys().map(|k| k.1).max()?);
        let (ny, nz) = (y1 - y0 + 1, z1 - z0 + 1);
        let mut cells = vec![(f32::INFINITY, f32::NEG_INFINITY); (ny * nz) as usize];
        for (&(y, z), &span) in &found {
            cells[((y - y0) * nz + z - z0) as usize] = span;
        }
        let rear = (y0..=y1).map(|row| {
            let rear = (z0..=z1).find(|&z| found.contains_key(&(row, z)))?;
            let outer = (rear..rear + 3).filter_map(|z| found.get(&(row, z))).map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
            Some((outer, rear as f32 * CELL))
        }).collect();
        let least = found.values().map(|s| s.0).fold(f32::INFINITY, f32::min);
        Some(Self { y0, z0, ny, nz, cells, rear, least })
    }

    fn cell(&self, y: i32, z: i32) -> Option<(f32, f32)> {
        let (i, j) = (y - self.y0, z - self.z0);
        if i < 0 || j < 0 || i >= self.ny || j >= self.nz { return None; }
        let span = self.cells[(i * self.nz + j) as usize];
        span.0.is_finite().then_some(span)
    }

    /// The cells within `reach` of `p`'s height and length, each with its distance in that plane.
    fn near(&self, p: Vec3, reach: f32) -> impl Iterator<Item = (f32, (f32, f32))> {
        let (y, z, n) = ((p.y / CELL).floor() as i32, (p.z / CELL).floor() as i32, (reach / CELL).ceil() as i32);
        let off = |v: f32, cell: i32| (cell as f32 * CELL - v).max(v - (cell + 1) as f32 * CELL).max(0.0);
        (y - n..=y + n).flat_map(move |i| (z - n..=z + n).filter_map(move |j| {
            Some((off(p.y, i).hypot(off(p.z, j)), self.cell(i, j)?))
        }))
    }

    /// Metres from `p` (x outward) to the leaf; inside it, minus the depth to its nearer face.
    pub fn gap(&self, p: Vec3, reach: f32) -> f32 {
        self.near(p, reach).map(|(flat, (inner, outer))| {
            let d = flat.hypot((inner - p.x).max(p.x - outer).max(0.0));
            if d > 0.0 { d } else { -(p.x - inner).min(outer - p.x) }
        }).fold(f32::INFINITY, f32::min)
    }

    /// The outer skin at height `y` along the rearmost strip of the leaf, which the jamb follows,
    /// and that edge's z.
    pub fn rear_skin(&self, y: f32) -> Option<(f32, f32)> {
        let i = (y / CELL).floor() as i32 - self.y0;
        usize::try_from(i).ok().and_then(|i| self.rear.get(i).copied().flatten())
    }

    /// [`Self::rear_skin`] blended over the rows about `y`: it changes evenly up the edge.
    fn edge(&self, y: f32) -> Option<(f32, f32)> {
        let t = y / CELL - 0.5;
        let (mut skin, mut rear, mut all) = (0.0, 0.0, 0.0_f32);
        for row in [t.floor() - 1.0, t.floor(), t.floor() + 1.0, t.floor() + 2.0] {
            let w = (2.0 - (t - row).abs()).max(0.0);
            if let Some((s, z)) = self.rear_skin((row + 0.5) * CELL) {
                (skin, rear, all) = (skin + s * w, rear + z * w, all + w);
            }
        }
        (all > 0.0).then(|| (skin / all, rear / all))
    }

    /// The way out of the leaf (x outward, z toward the nose) for a ball of `radius` at `p`: in
    /// toward the car, out (only for a body that stands by the door, `inside` 0), or back past
    /// the rear edge (`past_edge`), whichever is nearest. The three are weighed together, so
    /// that in the middle of the glass, where in and out are as far, it does not flip. Cells at
    /// the ball's rim count less, so the answer changes evenly as it passes an edge.
    fn way_out(&self, p: Vec3, radius: f32, inside: f32, past_edge: f32) -> Vec3 {
        if p.x + radius <= self.least { return Vec3::ZERO; }
        let (mut inward, mut outward) = (0.0_f32, 0.0_f32);
        for (flat, (inner, outer)) in self.near(p, radius + 0.06) {
            let w = 1.0 - smooth(radius * 0.6, radius + 0.06, flat);
            // (a body on its way in belongs inside a little before the leaf is on it)
            let past = smooth(outer + 0.08 * inside, outer + radius + 0.12 * inside, p.x);
            inward = inward.max((p.x - (inner - radius)) * w * (1.0 - past));
            outward = outward.max((outer + radius - p.x) * w * smooth(inner - radius, inner, p.x));
        }
        if inward <= 0.0 { return Vec3::ZERO; }
        let Some((_, rear)) = self.edge(p.y) else { return Vec3::new(-inward, 0.0, 0.0) };
        // a metre more: that way is not there
        let out = outward.max(0.0) + inside;
        let back = (p.z + radius - rear).max(0.0) + (1.0 - past_edge);
        let least = inward.min(out).min(back);
        let weigh = |d: f32| (-(d - least) / 0.03).exp();
        let way = Vec3::new(weigh(out) - weigh(inward), 0.0, -weigh(back));
        // in and out alone and alike: nothing to choose by, so it waits
        way / way.length().max(0.5) * least
    }

    /// The way out of the jamb (x outward, z toward the nose) for a ball of `radius` at `p`, the
    /// jamb running `back` behind the leaf's rear edge.
    fn jamb_push(&self, p: Vec3, radius: f32, back: f32, inside: f32) -> Vec3 {
        // (a little more: the rows are blended, the drawn edge is not)
        let radius = radius + 0.01;
        // A wrist can straddle the bottom row of the jamb as the driver
        // ducks. Keep the whole joint clear while it crosses that edge.
        let Some((skin, rear)) = [p.y, p.y + radius, p.y - radius].into_iter()
            .filter_map(|y| self.edge(y))
            .max_by(|a, b| a.1.total_cmp(&b.1)) else { return Vec3::ZERO };
        let (inward, outward) = (p.x - (skin - JAMB_IN - radius), skin - JAMB_OUT + radius - p.x);
        let (forward, behind) = (rear + radius - p.z, p.z - (rear - back - radius));
        // one fixed way for each side of the door, as far as the nearer face that way: a choice
        // between two ways would jump. It fades out at the faces it does not leave by
        let toward = |near: f32, far: f32, side: Vec3| {
            let least = (near.min(forward) * std::f32::consts::SQRT_2).min((far + 0.25) * 0.5).min(behind * 3.0).max(0.0);
            (side + Vec3::Z).normalize() * least
        };
        toward(inward, outward, Vec3::NEG_X) * inside + toward(outward, inward, Vec3::X) * (1.0 - inside)
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    super::smooth(a, b, x)
}

/// `body`'s leaf under `node`, read from its finest file once and kept for the run.
pub fn leaf_of(lib: &Library, body: &str, node: &str, side: f32) -> Option<&'static Leaf> {
    type Kept = BTreeMap<(String, String), Option<&'static Leaf>>;
    static KEPT: Mutex<Kept> = Mutex::new(BTreeMap::new());
    let lod = lib.meta.vehicle_lods.get(body)?.first()?;
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    *kept.entry((lod.sha256.clone(), node.to_owned())).or_insert_with(|| {
        let root = eo_data::DataPaths::discover().ok()?.repo_root;
        let model = crate::catalog::read_verified(&root, &lod.asset()).and_then(|bytes| Model::read(&bytes))
            .inspect_err(|e| eprintln!("vehicle {body}: {e:#}")).ok()?;
        Leaf::of(&model, node, side).map(|leaf| &*Box::leak(Box::new(leaf)))
    })
}

/// What a body gives to stay clear at one moment. In space its vectors are the world's (or the
/// car's), their lengths pose metres and radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Give {
    /// The trunk's slide over planted feet, and the turn of the chest (about its axis, rad).
    slide: Vec3,
    chest: Vec3,
    /// For the left and right side: the collar bone's turn, the free wrist's way, and the elbow's
    /// turn about the line from shoulder to wrist.
    shrug: [Vec3; 2],
    wrist: [Vec3; 2],
    swing: [f32; 2],
}

impl Give {
    /// The same seen from axes turned by `by`.
    pub fn turned(mut self, by: Quat) -> Self {
        for v in [&mut self.slide, &mut self.chest].into_iter().chain(&mut self.shrug).chain(&mut self.wrist) {
            *v = by * *v;
        }
        self
    }

    pub fn scaled(&self, by: f32) -> Self {
        let mut out = Self::default();
        out.add(self, by);
        out
    }

    fn add(&mut self, other: &Self, share: f32) {
        self.slide += other.slide * share;
        self.chest += other.chest * share;
        for k in 0..2 {
            self.shrug[k] += other.shrug[k] * share;
            self.wrist[k] += other.wrist[k] * share;
            self.swing[k] += other.swing[k] * share;
        }
    }

    /// `along` (evenly spaced) read at `at`, a place between two of them.
    pub fn at(along: &[Self], at: f32) -> Self {
        let Some(last) = along.len().checked_sub(1) else { return Self::default() };
        let at = at.clamp(0.0, last as f32);
        let (k, share) = (at as usize, at.fract());
        let mut out = Self::default();
        out.add(&along[k], 1.0 - share);
        out.add(&along[(k + 1).min(last)], share);
        out
    }
}

/// Each moment's give evened with its neighbours'.
pub fn even(along: &mut [Give]) {
    const WEIGHTS: [f32; 5] = [0.06, 0.22, 0.44, 0.22, 0.06];
    let was = along.to_vec();
    for (k, out) in along.iter_mut().enumerate() {
        *out = Give::default();
        for (n, w) in WEIGHTS.into_iter().enumerate() {
            out.add(&was[(k + n).saturating_sub(2).min(was.len() - 1)], w);
        }
    }
}

/// The open door about a person at this moment.
#[derive(Clone, Copy, Debug)]
pub struct Clear {
    pub leaf: &'static Leaf,
    /// World metres from the person's `pos` to the car's body space.
    pub car: Affine3A,
    /// Body space to where the leaf was built (the swing undone).
    pub unswing: Affine3A,
    /// +1 the car's left door, -1 its right.
    pub side: f32,
    /// 0 the body stands by the door (each part keeps to the face it is nearer), 1 it is on
    /// its way in (everything belongs on the car's side of the leaf).
    pub inside: f32,
    /// 1 while on the way in past the door: the body may give back past the leaf's rear edge
    /// (0 while the door is pulled shut, the jamb behind it).
    pub past_edge: f32,
    /// 0..1: comes and goes with the way through the door.
    pub amount: f32,
}

/// [`Clear`] as one pose sees it.
struct Space {
    clear: Clear,
    to_body: Affine3A,
    from_body: Affine3A,
}

impl Space {
    fn new(clear: Clear, rot: Quat, scale: f32) -> Self {
        let to_body = clear.car * Affine3A::from_scale_rotation_translation(Vec3::splat(scale), rot, Vec3::ZERO);
        Self { clear, to_body, from_body: to_body.inverse() }
    }

    /// The way out for a ball of `radius` (car's metres) at `at` (pose space), in pose space.
    fn push(&self, at: Vec3, radius: f32, back: f32) -> Vec3 {
        let c = &self.clear;
        let body = self.to_body.transform_point3(at);
        let flip = Vec3::new(c.side, 1.0, 1.0);
        let own = c.unswing.transform_point3(body) * flip;
        let leaf = c.unswing.inverse().transform_vector3(c.leaf.way_out(own, radius, c.inside, c.past_edge) * flip);
        let jamb = c.leaf.jamb_push(body * flip, radius, back, c.inside) * flip;
        self.from_body.transform_vector3(leaf + jamb) * c.amount
    }
}

const ARMS: [(usize, usize, usize); 2] = [(pp::J_L_UARM, pp::J_L_FARM, pp::J_L_HAND), (pp::J_R_UARM, pp::J_R_FARM, pp::J_R_HAND)];

/// The trunk slides over planted feet, the chest turns and each shoulder draws back on its own by
/// `give`; with the door about (`space`), by what is still in its way too.
fn trunk(pose: &mut BipPose, give: &mut Give, space: Option<&Space>, handle: [f32; 2]) {
    let level = Vec3::new(1.0, 0.0, 1.0);
    let along = feet_along(pose, Vec3::ZERO);
    const COLLARS: [(usize, usize); 2] = [(pp::J_L_CLAV, pp::J_L_UARM), (pp::J_R_CLAV, pp::J_R_UARM)];
    slide_hips(pose, give.slide, along);
    pose.rotate_subtree(pp::J_SPINE, Quat::from_scaled_axis(give.chest));
    for ((clav, _), by) in COLLARS.into_iter().zip(give.shrug) {
        pose.rotate_subtree(clav, Quat::from_scaled_axis(by));
    }
    let Some(space) = space else { return };
    for _ in 0..8 {
        // the elbows too, as an arm cannot give far on its own; nothing of the arm on the outer
        // handle
        let free = handle.map(|h| 1.0 - h);
        let pushes = [(pp::J_L_THIGH, 0.09 + AIR, 1.0), (pp::J_R_THIGH, 0.09 + AIR, 1.0), (pp::J_L_UARM, 0.07 + AIR, free[0]), (pp::J_R_UARM, 0.07 + AIR, free[1]), (pp::J_L_FARM, 0.05, free[0]), (pp::J_R_FARM, 0.05, free[1])]
            .map(|(j, radius, share)| space.push(pose.pos[j], radius, 0.08) * level * share);
        let all: f32 = pushes.iter().map(|p| p.length()).sum();
        if all < 1e-4 { return; }
        // the deeper one leads
        let want = pushes.iter().map(|&p| p * p.length()).sum::<Vec3>() / all;
        let to = (give.slide + want).clamp_length_max(SHIFT_M);
        slide_hips(pose, to - give.slide, along);
        give.slide = to;
        // the chest turns and leans as far as the shoulders still ask
        let by: Vec3 = [pp::J_L_UARM, pp::J_R_UARM].into_iter().zip(free).map(|(j, share)| {
            let lever = pose.pos[j] - pose.pos[pp::J_SPINE];
            lever.cross(space.push(pose.pos[j], 0.07 + AIR, 0.08) * share) / lever.length_squared().max(0.01)
        }).sum();
        // (mostly about the upright: a lean swings the head)
        let to = (give.chest + by).clamp(Vec3::new(-LEAN_RAD, -TURN_RAD, -LEAN_RAD), Vec3::new(LEAN_RAD, TURN_RAD, LEAN_RAD));
        pose.rotate_subtree(pp::J_SPINE, Quat::from_scaled_axis(to - give.chest));
        give.chest = to;
        for (((clav, upper), drawn), share) in COLLARS.into_iter().zip(&mut give.shrug).zip(free) {
            let lever = pose.pos[upper] - pose.pos[clav];
            let by = lever.cross(space.push(pose.pos[upper], 0.07 + AIR, 0.08) * share) / lever.length_squared().max(0.01);
            let to = (*drawn + by).clamp_length_max(SHRUG_RAD);
            pose.rotate_subtree(clav, Quat::from_scaled_axis(to - *drawn));
            *drawn = to;
        }
    }
}

/// Each wrist and elbow by `give`; with the door about (`space`), a hand that is free (`holds` 0)
/// also comes out by the shortest way, and an elbow turns, down and back by choice.
fn arms(pose: &mut BipPose, give: &mut Give, space: Option<&Space>, holds: [f32; 2], handle: [f32; 2]) {
    let swing = |pose: &mut BipPose, (upper, _, hand): (usize, usize, usize), by: f32| {
        let line = (pose.pos[hand] - pose.pos[upper]).normalize_or(Vec3::NEG_Y);
        let held = pose.dq[hand];
        pose.rotate_subtree(upper, Quat::from_axis_angle(line, by));
        keep_facing(pose, hand, held);
    };
    for (k, arm) in ARMS.into_iter().enumerate() {
        let ((upper, fore, hand), from) = (arm, pose.pos[arm.2]);
        set_wrist(pose, upper, fore, hand, from + give.wrist[k]);
        swing(pose, arm, give.swing[k]);
        let Some(space) = space else { continue };
        // a hand on a handle or a pull stays there, and the arm on the outer handle is rightly
        // round the door's edge: its elbow is not pushed either
        let (free, bend) = (1.0 - holds[k], 1.0 - handle[k]);
        for _ in 0..8 {
            let out = space.push(pose.pos[hand], 0.04 + AIR, 0.9) * free;
            let elbow = space.push(pose.pos[fore], 0.05 + AIR, 0.9) * bend;
            if out.length_squared() + elbow.length_squared() < 1e-6 { break; }
            // what the elbow cannot give by turning, a free wrist gives, never far in all
            give.wrist[k] = (give.wrist[k] + out + elbow * 0.6 * free).clamp_length_max(REACH_IN_M);
            set_wrist(pose, upper, fore, hand, from + give.wrist[k]);
            // the elbow about the line from shoulder to wrist: it moves only as much as the way
            // out lies along its circle, so it never flips
            let line = (pose.pos[hand] - pose.pos[upper]).normalize_or(Vec3::NEG_Y);
            let bone = pose.pos[fore] - pose.pos[upper];
            let radial = bone - line * bone.dot(line);
            let elbow = space.push(pose.pos[fore], 0.05 + AIR, 0.9) * bend;
            let want = elbow + Vec3::new(0.0, -0.4, -0.3) * elbow.length();
            let by = (want.dot(line.cross(radial.normalize_or_zero())) / radial.length().max(0.08)).clamp(-0.4, 0.4);
            let to = (give.swing[k] + by).clamp(-SWING_RAD, SWING_RAD);
            swing(pose, arm, to - give.swing[k]);
            give.swing[k] = to;
        }
    }
}

/// `pose` (complete but for this) moved by `give`, whose axes are the pose's own. The hand of
/// `grip` stays on its point. With the door about, `give` grows by what is still in its way.
fn go(pose: &mut BipPose, give: &mut Give, space: Option<&Space>, grip: Option<Grip>) {
    // the arm on a handle or a pull, by how firmly it is held
    let (mut holds, mut handle) = ([0.0; 2], [0.0; 2]);
    if let Some(grip) = grip && (grip.palm_up || grip.lean > 0.0) {
        let hand = usize::from(grip.right);
        holds[hand] = grip.weight.clamp(0.0, 1.0);
        if grip.palm_up { handle[hand] = holds[hand]; }
    }
    // the trunk gives way after the reach (which would lean back into the door), and the
    // holding arm alone takes the hand back to its point
    let holding = grip.map(|grip| (ARMS[usize::from(grip.right)], pose.pos[ARMS[usize::from(grip.right)].2], grip.weight.clamp(0.0, 1.0)));
    trunk(pose, give, space, handle);
    if let Some(((upper, fore, hand), wrist, weight)) = holding {
        let to = pose.pos[hand].lerp(wrist, weight);
        set_wrist(pose, upper, fore, hand, to);
    }
    arms(pose, give, space, holds, handle);
}

/// Plays `give` (world axes) on `pose`, a body turned `rot`.
pub(super) fn play(pose: &mut BipPose, rot: Quat, give: Give, grip: Option<Grip>) {
    go(pose, &mut give.turned(rot.inverse()), None, grip);
}

/// `give` (world axes) and what the door about `pose` asks beyond it.
pub fn more(mut pose: BipPose, rot: Quat, scale: f32, give: Give, clear: Clear, grip: Option<Grip>) -> Give {
    let mut own = give.turned(rot.inverse());
    go(&mut pose, &mut own, Some(&Space::new(clear, rot, scale)), grip);
    own.turned(rot)
}

/// The hand turned back to the way it faced (`held`), where it now is.
fn keep_facing(pose: &mut BipPose, hand: usize, held: Quat) {
    let back = held * pose.dq[hand].inverse();
    pose.rotate_subtree(hand, back);
}

/// The wrist to `wrist` by the arm alone, the elbow on the side it is, the hand facing as it did.
fn set_wrist(pose: &mut BipPose, upper: usize, fore: usize, hand: usize, wrist: Vec3) {
    if wrist.distance_squared(pose.pos[hand]) < 1e-8 { return; }
    let (held, pole) = (pose.dq[hand], pose.pos[fore] - pose.pos[upper]);
    pp::solve_two_bone_ik(pose, upper, fore, hand, wrist, pole);
    keep_facing(pose, hand, held);
}
