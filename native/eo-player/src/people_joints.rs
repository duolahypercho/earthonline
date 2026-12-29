//! (`--struck-joints`) A person whom a car knocks off their feet as thirteen parts on joints: they
//! fall, slide and lie like a body, and get up through a crouch. [`crate::people_contact`] says
//! when they fall and when they may stand up. A part's local axes are the bind pose's, so its
//! rotation is the turn from the bind pose that a drawn skeleton needs.
use crate::people_contact::WalkerTarget;
use crate::world::{CollisionWorld, layer};
use rapier3d::parry;
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PARTS: usize = 13;
pub const PELVIS: usize = 0;
/// Chest and belly: everything between the waist and the neck.
pub const TRUNK: usize = 1;
pub const HEAD: usize = 2;
/// The first part of each limb, left before right; the parts after it follow on.
pub const ARM: [usize; 2] = [3, 5];
pub const LEG: [usize; 2] = [7, 10];
/// The part each part hangs on (the pelvis on nothing).
pub const PARENT: [usize; PARTS] = [0, 0, 1, 1, 3, 1, 5, 0, 7, 8, 0, 10, 11];

/// A part's share of the body's mass. Winter, "Biomechanics and Motor Control of Human Movement",
/// table 4.1 (after Dempster 1955): pelvis, thorax and abdomen, head and neck, upper arm, forearm
/// and hand, thigh, shank, foot.
const MASS: [f32; PARTS] = [0.142, 0.355, 0.081, 0.028, 0.022, 0.028, 0.022, 0.100, 0.0465, 0.0145, 0.100, 0.0465, 0.0145];

/// Half a part's thickness as a share of the stature. Estimates: a person of 1.78 m has a chest
/// 0.23 m deep, a thigh 0.15 m, a shin 0.10 m, an upper arm 0.09 m, a forearm 0.075 m across.
const RADIUS: [f32; PARTS] = [0.062, 0.065, 0.050, 0.025, 0.021, 0.025, 0.021, 0.042, 0.028, 0.020, 0.042, 0.028, 0.020];

/// How far a joint goes about its x, y and z axis from standing straight with hanging arms,
/// degrees, for the left side; the right side is its mirror image. American Academy of Orthopaedic
/// Surgeons, "Joint Motion: Method of Measuring and Recording" (1965): waist 80 forward, 25 back,
/// 35 to a side, 45 round; neck 45, 45, 45, 60; elbow 150; hip 120, 30, 45 out, 30 in, 45 round;
/// knee 135; ankle 20 up, 50 down. The shoulder has [`SHOULDER`] instead.
const RANGE: [[[f32; 2]; 3]; PARTS] = {
    let shoulder = [[0.0; 2]; 3];
    let elbow = [[0.0, 150.0], [0.0; 2], [0.0; 2]];
    let hip = [[-120.0, 30.0], [-45.0, 45.0], [-30.0, 45.0]];
    let knee = [[0.0, 135.0], [0.0; 2], [0.0; 2]];
    let ankle = [[-20.0, 50.0], [0.0; 2], [0.0; 2]];
    [
        [[0.0; 2]; 3],
        [[-25.0, 80.0], [-45.0, 45.0], [-35.0, 35.0]],
        [[-45.0, 45.0], [-60.0, 60.0], [-45.0, 45.0]],
        shoulder,
        elbow,
        shoulder,
        elbow,
        hip,
        knee,
        ankle,
        hip,
        knee,
        ankle,
    ]
};

/// Where an upper arm goes, for the left side: as far from this direction as the angle says,
/// degrees. The same source has 180 forward and 60 back, 180 out, and level 135 across and 45 back:
/// all of them lie within 111 degrees of it, and what lies past it is behind the back and the neck.
/// (Angles about single axes say nothing near half a turn.)
const SHOULDER: ([f32; 3], f32) = ([0.717, -0.358, 0.597], 111.0);
/// How far the left upper arm turns about itself, seen down the arm: 90 outward, 70 inward (as above).
const SHOULDER_TWIST: [f32; 2] = [-90.0, 70.0];

/// Elbow, knee and ankle turn about one axis.
const fn hinged(part: usize) -> bool {
    matches!(part, 4 | 6 | 8 | 9 | 11 | 12)
}

/// The share of a limb's own weight that its joint carries before it gives. Crash dummies are set
/// to hold a level limb just so (1 g); someone taken by surprise holds less. Estimate.
const TONE: f32 = 0.3;
/// The joint speed at which that resistance is whole, rad/s. Estimate.
const TONE_AT: f32 = 1.5;
/// As the capsule's ([`crate::people_contact`]): with the road's 0.85 it slides at 0.59, with a
/// car's 0.4 at 0.36. (Paas, Östh and Davidsson, IRCOBI 2015, IRC-15-64, simulate with 0.7 and 0.5.
/// Here that moves a head no nearer to its measured way, and throws end short of their bands.)
const FRICTION: f32 = 0.32;
/// People on joints at once. Each costs about 0.1 ms a step (`struck_joints_cost`).
pub const MOST_JOINTED: usize = 6;
/// Rounds of the solver beyond the world's own. With 6 a joint can stay past its range.
const MORE_ROUNDS: usize = 12;
/// The same as they are struck and while they go faster than [`FAST`], so also as they land. With 12
/// a blow at 60 km/h drives a part 0.13 m into the car and a landing bends an elbow 54 degrees too
/// far; with 18 these are 0.07 m and 28 degrees.
const FAST_ROUNDS: usize = 18;
/// m/s.
const FAST: f32 = 3.0;
/// Steps after the change to joints in which the car may still reach parts that it has not touched.
const STRIKE_STEPS: u32 = 5;
/// How fast a joint that a blow drove past its range comes back, rad/s.
const COMES_BACK: f32 = 10.0;

/// Getting up from the floor, s: to sitting or to hands and knees, to a crouch, to standing.
/// Healthy adults take about 2 to 3 s for all of it. Estimate.
const RISE_S: [f32; 3] = [0.9, 0.7, 0.8];
/// The last of it, in which the walk or stand of the crowd takes over, s.
const RESUME_S: f32 = 0.4;

static STRUCK_JOINTS: AtomicBool = AtomicBool::new(false);

/// (`--struck-joints`) Off: a struck person falls in one piece.
pub fn set_struck_joints(on: bool) {
    STRUCK_JOINTS.store(on, Ordering::Relaxed);
}

pub fn struck_joints() -> bool {
    STRUCK_JOINTS.load(Ordering::Relaxed)
}

/// Where a figure's parts begin and end in its bind pose, metres at this person's size: feet at
/// the origin, +Y up, +Z ahead, +X to their left.
#[derive(Clone, Copy, Debug)]
pub struct Figure {
    /// The joint a part turns about; for the pelvis its middle.
    pub joint: [Vector; PARTS],
    pub end: [Vector; PARTS],
}

/// How a figure stands or lies: its pelvis, and every part's turn from the bind pose.
#[derive(Clone, Copy, Debug)]
pub struct Stance {
    pub pelvis: Vector,
    pub turns: [Rotation; PARTS],
}

/// Says how the crowd draws a person now, about their feet: from there they fall.
pub type Drawn = Arc<dyn Fn(&WalkerTarget) -> Option<(Figure, Stance)> + Send + Sync>;

/// A struck person for the drawing, in the world.
#[derive(Clone, Copy, Debug)]
pub struct JointedPose {
    pub stance: Stance,
    /// How far the crowd's own pose has taken over again, 0 to 1.
    pub resumed: f32,
}

impl Stance {
    /// (Arrays: the physics has a glam of its own.)
    pub fn from_arrays(pelvis: [f32; 3], turns: [[f32; 4]; PARTS]) -> Self {
        Self { pelvis: pelvis.into(), turns: turns.map(Rotation::from_array) }
    }

    pub fn to_arrays(&self) -> ([f32; 3], [[f32; 4]; PARTS]) {
        (self.pelvis.to_array(), self.turns.map(|t| t.to_array()))
    }
}

impl Figure {
    pub fn from_arrays(joint: [[f32; 3]; PARTS], end: [[f32; 3]; PARTS]) -> Self {
        Self { joint: joint.map(Vector::from_array), end: end.map(Vector::from_array) }
    }

    /// Someone of this height with hanging arms. Drillis and Contini (1966), as Winter's figure
    /// 4.1 has them: segment lengths as shares of the stature. The hip joints' distance (0.111) is
    /// an estimate; that figure gives the breadth of the hips (0.191).
    pub fn of_height(h: f32) -> Self {
        let at = |x: f32, y: f32, z: f32| Vector::new(x, y, z) * h;
        let (mut joint, mut end) = ([Vector::ZERO; PARTS], [Vector::ZERO; PARTS]);
        // The waist: abdomen over pelvis, between the hips (0.530) and the shoulders (0.818).
        (joint[PELVIS], end[PELVIS]) = (at(0.0, 0.545, 0.0), at(0.0, 0.605, 0.0));
        (joint[TRUNK], end[TRUNK]) = (at(0.0, 0.605, 0.0), at(0.0, 0.830, 0.0));
        (joint[HEAD], end[HEAD]) = (at(0.0, 0.830, 0.0), at(0.0, 1.0, 0.0));
        for (side, x) in [(0, 1.0), (1, -1.0)] {
            let (a, l) = (ARM[side], LEG[side]);
            (joint[a], end[a]) = (at(0.129 * x, 0.818, 0.0), at(0.129 * x, 0.632, 0.0));
            (joint[a + 1], end[a + 1]) = (end[a], at(0.129 * x, 0.400, 0.0));
            (joint[l], end[l]) = (at(0.0555 * x, 0.530, 0.0), at(0.0555 * x, 0.285, 0.0));
            (joint[l + 1], end[l + 1]) = (end[l], at(0.0555 * x, 0.039, 0.0));
            (joint[l + 2], end[l + 2]) = (end[l + 1], at(0.0555 * x, 0.020, 0.110));
        }
        Self { joint, end }
    }

    pub fn standing(&self) -> Stance {
        Stance { pelvis: self.joint[PELVIS], turns: [Rotation::IDENTITY; PARTS] }
    }

    fn height(&self) -> f32 {
        self.end[HEAD].y.max(self.joint[HEAD].y)
    }

    /// Where every part's joint is in `stance`.
    pub fn places(&self, stance: &Stance) -> [Vector; PARTS] {
        let mut at = [stance.pelvis; PARTS];
        for part in 1..PARTS {
            let on = PARENT[part];
            at[part] = at[on] + stance.turns[on] * (self.joint[part] - self.joint[on]);
        }
        at
    }

    /// The turn that hangs a limb straight down, undone: from standing straight with hanging arms
    /// to the bind pose, in which arms may stand out.
    fn hung(&self, part: usize) -> Rotation {
        if part < ARM[0] || part == LEG[0] + 2 || part == LEG[1] + 2 {
            return Rotation::IDENTITY;
        }
        Rotation::from_rotation_arc(Vector::NEG_Y, (self.end[part] - self.joint[part]).normalize_or(Vector::NEG_Y))
    }

    fn shape(&self, part: usize) -> parry::shape::Capsule {
        let (a, b, r) = self.capsule(part);
        parry::shape::Capsule::new(a, b, r)
    }

    /// A part as a capsule about its joint: both ends and the radius.
    pub fn capsule(&self, part: usize) -> (Vector, Vector, f32) {
        let r = RADIUS[part] * self.height();
        let along = self.end[part] - self.joint[part];
        let dir = along.normalize_or(Vector::Y);
        match part {
            // Across the hips.
            PELVIS => {
                let half = Vector::X * ((self.joint[LEG[0]] - self.joint[PELVIS]).x.abs() * 0.8);
                (half, -half, r)
            }
            TRUNK => (dir * r * 0.6, along - dir * r * 0.8, r),
            HEAD => (dir * r * 0.9, along - dir * r, r),
            // From under the heel to the toes, on the sole.
            9 | 12 => {
                let sole = Vector::Y * (r - self.joint[part].y);
                (sole - Vector::Z * r, Vector::new(along.x, r - self.joint[part].y, along.z.max(2.0 * r)), r)
            }
            _ => (Vector::ZERO, along, r),
        }
    }

    /// How low the figure reaches in `stance`.
    fn lowest(&self, stance: &Stance) -> f32 {
        let at = self.places(stance);
        (0..PARTS).fold(f32::MAX, |low, part| {
            let (a, b, r) = self.capsule(part);
            low.min((at[part] + stance.turns[part] * a).y.min((at[part] + stance.turns[part] * b).y) - r)
        })
    }
}

/// How far on along `way`, as a share of it from 1 back to -1, a `shape` that is at `at` just touches
/// `car`, if it is in its path.
fn reach(physics: &PhysicsWorld, car: RigidBodyHandle, shape: &dyn parry::shape::Shape, at: &Pose, way: Vector) -> Option<f32> {
    let own = |_: ColliderHandle, c: &Collider| c.parent() == Some(car);
    let filter = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::VEHICLE, InteractionTestMode::And)).predicate(&own);
    let options = ShapeCastOptions { max_time_of_impact: 2.0, target_distance: 0.0, stop_at_penetration: true, compute_impact_geometry_on_penetration: false };
    let from = Pose::from_parts(at.translation + way, at.rotation);
    Some(1.0 - physics.cast_shape(&from, -way, shape, options, filter)?.1.time_of_impact)
}

/// Whether `car`, which comes on by `way` in a step, has reached more than an arm of someone in
/// `stance` or does so within half a step: a step is long (0.19 m at 40 km/h), and they change to
/// joints in the one nearest the touch.
pub(crate) fn in_the_way(physics: &PhysicsWorld, car: RigidBodyHandle, figure: &Figure, stance: &Stance, way: Vector) -> bool {
    let at = figure.places(stance);
    (0..PARTS).filter(|part| !is_arm(*part)).any(|part| reach(physics, car, &figure.shape(part), &Pose::from_parts(at[part], stance.turns[part]), way).is_some_and(|on| on > -0.5))
}

fn is_arm(part: usize) -> bool {
    (ARM[0]..LEG[0]).contains(&part)
}

/// `q`'s turn about its own x, y and z axis, rad.
fn about(q: Rotation) -> [f32; 3] {
    // Use the same precision as the tire replay. Rounding an angle differently at a
    // stop can change which motor brakes the limb on the next step.
    let s = if q.w < 0.0 { -1.0 } else { 1.0 };
    [q.x, q.y, q.z].map(|v| 2.0 * f64::from(s * v).atan2(f64::from(s * q.w)) as f32)
}

/// One joint as it was made: its frames on both parts and its range about each axis, rad.
#[derive(Clone, Copy)]
struct Held {
    on: Rotation,
    of: Rotation,
    /// Of a shoulder: about the arm, then how far the arm leaves the frame's x axis.
    range: [[f32; 2]; 3],
    shoulder: bool,
}

impl Held {
    /// `on` and `of` are the turns of the part it hangs on and of the part itself as they start.
    fn new(figure: &Figure, part: usize, on: Rotation, of: Rotation) -> Self {
        let (up, down) = (figure.hung(PARENT[part]), figure.hung(part));
        let mut range = RANGE[part].map(|r| r.map(f32::to_radians));
        if part >= ARM[1] && part < LEG[0] || part >= LEG[1] {
            for axis in [1, 2] {
                range[axis] = [-range[axis][1], -range[axis][0]];
            }
        }
        let held = if hinged(part) {
            // From here on turns of the lower part as the upper part sees them.
            let bent = (on * up).inverse() * of * down;
            let foot = part == LEG[0] + 2 || part == LEG[1] + 2;
            let elbow = part < LEG[0];
            let mut axis = if elbow { Vector::NEG_X } else { Vector::X };
            let mut angle = about(bent)[0];
            if !foot {
                let lower = bent * Vector::NEG_Y;
                // A limb that is bent shows its own axis; a straight one bends as people do.
                let shown = Vector::NEG_Y.cross(lower);
                if shown.length() > 0.26 && lower.y < 0.97 && shown.normalize().dot(axis) > 0.3 {
                    axis = shown.normalize();
                }
                angle = f64::from(axis.dot(shown)).atan2(f64::from(-lower.y)) as f32;
            }
            let frame = Rotation::from_rotation_arc(Vector::X, axis);
            let of = down * bent.inverse() * frame * Rotation::from_rotation_x(angle);
            Self { on: up * frame, of, range, shoulder: false }
        } else if part < LEG[0] && part >= ARM[0] {
            let side = if part == ARM[0] { 1.0 } else { -1.0 };
            let (way, reach) = (Vector::from_array(SHOULDER.0) * Vector::new(side, 1.0, 1.0), SHOULDER.1.to_radians());
            let twist = SHOULDER_TWIST.map(f32::to_radians);
            let twist = if part == ARM[0] { twist } else { [-twist[1], -twist[0]] };
            let along = Rotation::from_rotation_arc(Vector::X, Vector::NEG_Y);
            let on = up * Rotation::from_rotation_arc(Vector::NEG_Y, way.normalize()) * along;
            Self { on, of: down * along, range: [twist, [-1.0, reach], [-1.0, 1.0]], shoulder: true }
        } else {
            // From the middle of its longest range, so that no turn comes near half of one.
            let middle = (range[0][0] + range[0][1]) * 0.5;
            range[0] = range[0].map(|r| r - middle);
            Self { on: up * Rotation::from_rotation_x(middle), of: down, range, shoulder: false }
        };
        // Someone who already stands past a range keeps that much.
        let now = held.angles(on, of);
        let range = std::array::from_fn(|k| [held.range[k][0].min(now[k]), held.range[k][1].max(now[k])]);
        if hinged(part) { Self { range: [range[0], [0.0; 2], [0.0; 2]], ..held } } else { Self { range, ..held } }
    }

    fn angles(&self, on: Rotation, of: Rotation) -> [f32; 3] {
        let turn = (on * self.on).inverse() * of * self.of;
        if self.shoulder { [about(turn)[0], f64::from((turn * Vector::X).x.clamp(-1.0, 1.0)).acos() as f32, 0.0] } else { about(turn) }
    }

    /// The range that this joint leaves first when its outer part turns by `spin` (rad/s, against
    /// the other) for `dt`: the axis in the world about which that angle grows, and the rate about
    /// it that brings it to the range's end.
    fn leaves(&self, axes: usize, on: Rotation, of: Rotation, spin: Vector, dt: f32) -> Option<(Vector, f32)> {
        const E: f32 = 2e-3;
        let now = self.angles(on, of);
        let past = |a: f32, k: usize| (a - self.range[k][1]).max(0.0) + (a - self.range[k][0]).min(0.0);
        // (A turn changes no angle here faster than about three times its own rate.)
        let far = 3.0 * spin.length() * dt;
        if (0..axes).all(|k| past(now[k] - far, k) >= 0.0 && past(now[k] + far, k) <= 0.0) {
            return None;
        }
        let grows = [Vector::X, Vector::Y, Vector::Z].map(|v| self.angles(on, Rotation::from_scaled_axis(v * E) * of));
        let mut most = (0.0f32, None);
        for k in 0..axes {
            let way = Vector::new(grows[0][k] - now[k], grows[1][k] - now[k], grows[2][k] - now[k]) / E;
            let over = past(now[k] + way.dot(spin) * dt, k);
            // (Past 5 it is no slope but the jump at half a turn.)
            if over.abs() > most.0 && (0.2..5.0).contains(&way.length()) {
                let end = self.range[k][usize::from(over > 0.0)];
                let rate = (end - now[k]) / dt;
                let rate = if over > 0.0 { rate.max(-COMES_BACK) } else { rate.min(COMES_BACK) };
                most = (over.abs(), Some((way.normalize(), rate / way.length())));
            }
        }
        most.1
    }
}

/// What resists a joint's turning: a motor that holds still with so much torque, N m. When the
/// joint is about to leave its range the motor stops it there instead.
#[derive(Clone, Copy)]
struct Tone {
    joint: ImpulseJointHandle,
    hold: f32,
    stops: bool,
}

/// A person on joints.
pub(crate) struct Limp {
    pub(crate) figure: Figure,
    pub(crate) parts: [RigidBodyHandle; PARTS],
    colliders: [ColliderHandle; PARTS],
    joints: [Held; PARTS],
    tones: [Tone; PARTS],
    /// Limbs that began inside the body or another limb and pass through it until they are clear.
    inside: [bool; 4],
    /// The car has reached more of them than an arm.
    met: bool,
    /// They go fast and have the more rounds of the solver.
    fast: bool,
    /// Steps they have lain still on the ground, and since they fell.
    pub(crate) still: u16,
    pub(crate) steps: u32,
}

/// What touched a person on joints in the last step.
pub(crate) struct Touch {
    /// The cars' whole blow, N s.
    pub(crate) car: f32,
    pub(crate) by_car: bool,
    pub(crate) ground: bool,
}

const LIMBS: [std::ops::Range<usize>; 4] = [3..5, 5..7, 7..10, 10..13];
/// The bodies' own layers: core, arms, left leg, right leg.
const OWN: Group = layer::BODY_CORE.union(layer::BODY_ARM).union(layer::BODY_LEFT_LEG).union(layer::BODY_RIGHT_LEG);

/// Whether a car touches this part of someone.
fn touches_a_car(physics: &PhysicsWorld, own: ColliderHandle) -> bool {
    physics.narrow_phase.contact_pairs_with(own).filter(|p| p.has_any_active_contact()).any(|pair| {
        let other = if pair.collider1 == own { pair.collider2 } else { pair.collider1 };
        physics.colliders.get(other).is_some_and(|c| c.collision_groups().memberships.contains(layer::VEHICLE))
    })
}

fn groups(part: usize, own: bool) -> InteractionGroups {
    let (is, meets) = match part {
        0..=2 => (layer::BODY_CORE, OWN.difference(layer::BODY_CORE)),
        3..=6 => (layer::BODY_ARM, OWN),
        7..=9 => (layer::BODY_LEFT_LEG, OWN.difference(layer::BODY_LEFT_LEG)),
        _ => (layer::BODY_RIGHT_LEG, OWN.difference(layer::BODY_RIGHT_LEG)),
    };
    let others = layer::WORLD | layer::STREET | layer::VEHICLE | layer::BOAT | layer::CHARACTER | layer::WALKER;
    InteractionGroups::new(layer::PEDESTRIAN | is, if own { others | meets } else { others }, InteractionTestMode::And)
}

impl Limp {
    /// Take the figure as it stands in the world; `moving` is the velocity of any point of it.
    pub(crate) fn new(physics: &mut PhysicsWorld, figure: Figure, stance: &Stance, mass: f32, moving: impl Fn(Vector) -> Vector, spin: Vector) -> Self {
        let at = figure.places(stance);
        let mut parts = [RigidBodyHandle::invalid(); PARTS];
        let mut colliders = [ColliderHandle::invalid(); PARTS];
        for part in 0..PARTS {
            parts[part] = physics.insert_body(
                RigidBodyBuilder::dynamic().additional_solver_iterations(FAST_ROUNDS).pose(Pose::from_parts(at[part], stance.turns[part])).ccd_enabled(true).build(),
            );
            let (a, b, r) = figure.capsule(part);
            let shape = ColliderBuilder::capsule_from_endpoints(a, b, r).mass(MASS[part] * mass).friction(FRICTION).restitution(0.0).collision_groups(groups(part, false));
            colliders[part] = physics.insert_collider(shape, Some(parts[part]));
            let middle = at[part] + stance.turns[part] * ((a + b) * 0.5);
            let body = &mut physics.bodies[parts[part]];
            body.set_linvel(moving(middle), true);
            body.set_angvel(spin, true);
        }
        let gravity = crate::tuning::GRAVITY_MPS2 as f32;
        let mut tones = [Tone { joint: ImpulseJointHandle::invalid(), hold: 0.0, stops: false }; PARTS];
        let joints: [Held; PARTS] = std::array::from_fn(|part| {
            let on = PARENT[part];
            let held = Held::new(&figure, part, stance.turns[on], stance.turns[part]);
            if part == PELVIS {
                return held;
            }
            // The limb beyond this joint, level.
            let mut hold = 0.0;
            for far in part..PARTS {
                let mut up = far;
                while up > part {
                    up = PARENT[up];
                }
                if up == part {
                    let (a, b, _) = figure.capsule(far);
                    hold += MASS[far] * mass * gravity * (figure.joint[far] + (a + b) * 0.5 - figure.joint[part]).length();
                }
            }
            let hold = hold * TONE;
            // The solver turns a joint about the axes of its first body. That is the outer part: a limb
            // that stands across the one it hangs on must still not roll about itself. So every angle is
            // seen from the other side.
            let of = Pose::from_parts(Vector::ZERO, held.of);
            let to = Pose::from_parts(figure.joint[part] - figure.joint[on], held.on);
            let new = |locked| GenericJointBuilder::new(locked).local_frame1(of).local_frame2(to).contacts_enabled(false);
            let axes = &[JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ][..if hinged(part) { 1 } else { 3 }];
            let mut joint = new(if hinged(part) { JointAxesMask::LOCKED_REVOLUTE_AXES } else { JointAxesMask::LOCKED_SPHERICAL_AXES });
            for (k, &axis) in axes.iter().enumerate().take(if held.shoulder { 2 } else { 3 }) {
                let [least, most] = held.range[k];
                joint = joint.limits(axis, if held.shoulder && k == 1 { [least, most] } else { [-most, -least] });
            }
            let tone = |joint: GenericJointBuilder| {
                axes.iter().fold(joint, |joint, &axis| {
                    joint.motor_model(axis, MotorModel::ForceBased).motor_velocity(axis, 0.0, hold / TONE_AT).motor_max_force(axis, hold)
                })
            };
            if held.shoulder {
                joint = joint.coupled_axes(JointAxesMask::ANG_Y | JointAxesMask::ANG_Z);
            }
            let motor = if hinged(part) {
                physics.insert_impulse_joint(parts[part], parts[on], tone(joint).build())
            } else {
                // A joint beside it, so that its axes are free.
                let motor = physics.insert_impulse_joint(parts[part], parts[on], tone(new(JointAxesMask::empty())).build());
                physics.insert_impulse_joint(parts[part], parts[on], joint.build());
                motor
            };
            tones[part] = Tone { joint: motor, hold, stops: false };
            held
        });
        Self { figure, parts, colliders, joints, tones, inside: [true; 4], met: false, fast: true, still: 0, steps: 0 }
    }

    pub(crate) fn remove(&self, physics: &mut PhysicsWorld) {
        for part in self.parts {
            physics.remove_body(part);
        }
    }

    pub(crate) fn stance(&self, physics: &PhysicsWorld) -> Stance {
        Stance { pelvis: physics.bodies[self.parts[PELVIS]].translation(), turns: self.parts.map(|p| *physics.bodies[p].rotation()) }
    }

    /// The middle of their mass and how it moves.
    pub(crate) fn middle(&self, physics: &PhysicsWorld) -> (Vector, Vector) {
        let mut sum = (Vector::ZERO, Vector::ZERO);
        for (part, share) in self.parts.into_iter().zip(MASS) {
            let body = &physics.bodies[part];
            sum.0 += body.center_of_mass() * share;
            sum.1 += body.linvel() * share;
        }
        sum
    }

    pub(crate) fn touched(&self, physics: &PhysicsWorld) -> Touch {
        let mut touch = Touch { car: 0.0, by_car: false, ground: false };
        for own in self.colliders {
            for pair in physics.narrow_phase.contact_pairs_with(own).filter(|p| p.has_any_active_contact()) {
                let other = if pair.collider1 == own { pair.collider2 } else { pair.collider1 };
                let Some(other) = physics.colliders.get(other) else { continue };
                let is = other.collision_groups().memberships;
                if is.contains(layer::VEHICLE) {
                    touch.by_car = true;
                    touch.car += pair.total_impulse_magnitude();
                }
                touch.ground |= is.intersects(layer::WORLD | layer::STREET | layer::BOAT);
            }
        }
        touch
    }

    /// Before a physics step: how far ahead each part looks for contacts, and which limbs may touch
    /// the rest of the body.
    pub(crate) fn prepare(&mut self, physics: &mut PhysicsWorld) {
        self.steps += 1;
        let dt = crate::tuning::FIXED_STEP_S as f32;
        // A car that comes on fast is inside a limb before it touches it, and throws it anywhere.
        let (middle, goes) = self.middle(physics);
        let near = Aabb::from_half_extents(middle, Vector::splat(self.figure.height()));
        let cars = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::VEHICLE, InteractionTestMode::And));
        let mut cars: Vec<RigidBodyHandle> = physics.intersect_aabb_conservative(near, cars).filter_map(|(_, c)| c.parent()).collect();
        cars.dedup();
        if self.steps <= STRIKE_STEPS {
            for &car in &cars {
                self.meet(physics, car, dt);
                self.give_way(physics, car, dt);
            }
        }
        let mut fast = self.steps <= STRIKE_STEPS || goes.length() > FAST;
        for (part, handle) in self.parts.into_iter().enumerate() {
            let body = &physics.bodies[handle];
            let comes = cars.iter().map(|car| (physics.bodies[*car].velocity_at_point(body.center_of_mass()) - body.linvel()).length() * dt).fold(0.0f32, f32::max);
            let body = &mut physics.bodies[handle];
            // A swinging hand can hit the ground while the centre of the forearm
            // is still rising. Half the velocity difference is the rotational part
            // of either tip's motion about the centre of the capsule.
            let (a, b, radius) = self.figure.capsule(part);
            let velocity = |p| body.velocity_at_point(body.position() * p);
            let (va, vb) = (velocity(a), velocity(b));
            fast |= va.length_squared().max(vb.length_squared()) > FAST * FAST;
            let falls = -va.y.min(vb.y) * dt;
            let sweep = 0.5 * (va - vb).length() * dt;
            let travel = falls.max(sweep);
            let ahead = if comes > radius {
                comes.min(0.5)
            } else if travel > 0.5 * radius {
                travel.min(3.0 * radius)
            } else {
                0.0
            };
            if body.soft_ccd_prediction() != ahead {
                body.set_soft_ccd_prediction(ahead);
            }
        }
        if self.fast != fast {
            self.fast = fast;
            let rounds = if self.fast { FAST_ROUNDS } else { MORE_ROUNDS };
            self.parts.iter().for_each(|part| physics.bodies[*part].set_additional_solver_iterations(rounds));
        }
        self.stop_at_the_ranges(physics, dt);
        for (limb, inside) in LIMBS.into_iter().zip(&mut self.inside) {
            if !*inside {
                continue;
            }
            let clear = limb.clone().all(|a| {
                (0..PARTS).filter(|b| !limb.contains(b) && PARENT[a] != *b).all(|b| {
                    let (a, b) = (&physics.colliders[self.colliders[a]], &physics.colliders[self.colliders[b]]);
                    parry::query::intersection_test(a.position(), a.shape(), b.position(), b.shape()).is_ok_and(|hit| !hit.intersecting)
                })
            });
            if clear {
                *inside = false;
                for part in limb {
                    physics.colliders[self.colliders[part]].set_collision_groups(groups(part, true));
                }
            }
        }
    }

    /// Moves them to where `car` just touches the first of them but an arm, once: up to half a step's
    /// way back or on. From there the solver has the whole blow, with the joints in it.
    fn meet(&mut self, physics: &mut PhysicsWorld, car: RigidBodyHandle, dt: f32) {
        if self.met {
            return;
        }
        let mut to: Option<Vector> = None;
        for part in (0..PARTS).filter(|part| !is_arm(*part)) {
            let (at, way) = self.comes(physics, car, part, dt);
            if way.length() < 1e-3 {
                continue;
            }
            let Some(on) = reach(physics, car, &self.figure.shape(part), &at, way).filter(|on| *on > -0.5) else { continue };
            if to.is_none_or(|to| to.dot(way) < (way * on).dot(way)) {
                // (2 mm into it, that the solver takes it for a touch.)
                to = Some(way * on - way.normalize() * 0.002);
            }
        }
        let Some(to) = to else { return };
        self.met = true;
        for part in self.parts {
            let body = &mut physics.bodies[part];
            body.set_translation(body.translation() + to, true);
        }
    }

    /// Where a part is, and `car`'s way against it in a step.
    fn comes(&self, physics: &PhysicsWorld, car: RigidBodyHandle, part: usize, dt: f32) -> (Pose, Vector) {
        let body = &physics.bodies[self.parts[part]];
        let at = *body.position();
        (at, (physics.bodies[car].velocity_at_point(at.translation) - body.linvel()) * dt)
    }

    /// The solver looks ahead by a body's own speed only, so it first sees a car that comes on at
    /// someone who stands still when it is deep in their other leg. So each part that `car` would run
    /// into within this step gets the speed at which it is just touched at the end of it, and `car`
    /// loses that much.
    fn give_way(&self, physics: &mut PhysicsWorld, car: RigidBodyHandle, dt: f32) {
        let mut back = Vec::new();
        for part in 0..PARTS {
            let (at, way) = self.comes(physics, car, part, dt);
            if way.length() < 0.5 * RADIUS[part] * self.figure.height() || touches_a_car(physics, self.colliders[part]) {
                continue;
            }
            // Where it is touched first, and at both its ends.
            let whole = self.figure.shape(part);
            let ball = parry::shape::Ball::new(whole.radius);
            let shapes: [(&dyn parry::shape::Shape, Vector); 3] = [(&whole, Vector::ZERO), (&ball, whole.segment.a), (&ball, whole.segment.b)];
            let was = physics.bodies[self.parts[part]].linvel();
            for (shape, end) in shapes {
                let at = Pose::from_parts(at.translation + at.rotation * end, at.rotation);
                let Some(on) = reach(physics, car, shape, &at, way) else { continue };
                let there = Pose::from_parts(at.translation + way * on, at.rotation);
                let hits = physics.bodies[car].colliders().iter().filter_map(|c| {
                    let car = &physics.colliders[*c];
                    parry::query::contact(car.position(), car.shape(), &there, shape, 0.05).ok()?
                });
                let Some(hit) = hits.min_by(|a, b| a.dist.total_cmp(&b.dist)) else { continue };
                let needs = way.dot(hit.normal1).max(0.0) * (1.0 + on).min(1.0) / dt;
                let body = &mut physics.bodies[self.parts[part]];
                let gains = hit.normal1 * (needs - (body.linvel() - was).dot(hit.normal1)).max(0.0);
                body.set_linvel(body.linvel() + gains, true);
                back.push((-gains * body.mass(), hit.point2 - way * on));
            }
        }
        let car = &mut physics.bodies[car];
        if car.is_dynamic() {
            back.into_iter().for_each(|(blow, at)| car.apply_impulse_at_point(blow, at, true));
        }
    }

    /// The solver's own limits act once a joint is past its range, and about the wrong axis on a
    /// shoulder that swings round. Here a joint is stopped in the step that would leave its range.
    fn stop_at_the_ranges(&mut self, physics: &mut PhysicsWorld, dt: f32) {
        for part in 1..PARTS {
            let (own, on) = (&physics.bodies[self.parts[part]], &physics.bodies[self.parts[PARENT[part]]]);
            let leaves = self.joints[part].leaves(if hinged(part) { 1 } else { 3 }, *on.rotation(), *own.rotation(), own.angvel() - on.angvel(), dt);
            let tone = &mut self.tones[part];
            let leaves = leaves.or_else(|| {
                // Beyond a right angle the limb has folded back on itself. If it
                // reverses against the stop, keep its return speed through contact
                // until it actually clears the stop. Releasing on prediction alone
                // lets a landing pull the two hinge axes apart.
                if !tone.stops || !hinged(part) { return None; }
                let held = &self.joints[part];
                let angle = held.angles(*on.rotation(), *own.rotation())[0];
                let [low, high] = held.range[0];
                if angle.abs() <= std::f32::consts::FRAC_PI_2 || (low..=high).contains(&angle) { return None; }
                let axis = (*own.rotation() * held.of) * Vector::X;
                Some((axis, axis.dot(own.angvel() - on.angvel())))
            });
            if leaves.is_none() && !tone.stops {
                continue;
            }
            tone.stops = leaves.is_some();
            let turn = *own.rotation();
            let Some(joint) = physics.impulse_joints.get_mut(tone.joint, false) else { continue };
            let axis = JointAxis::AngX;
            let Some((way, rate)) = leaves else {
                joint.data.set_motor_velocity(axis, 0.0, tone.hold / TONE_AT).set_motor_max_force(axis, tone.hold);
                continue;
            };
            if !hinged(part) {
                joint.data.local_frame1.rotation = Rotation::from_rotation_arc(Vector::X, (turn.inverse() * way).normalize());
            }
            // (The motor turns the inner part against the outer one.)
            // After the strike, the ground can reverse a limb within a step.
            // Do not let the motor drive it back at its impact speed.
            let rate = if self.steps > STRIKE_STEPS { rate.clamp(-COMES_BACK, COMES_BACK) } else { rate };
            joint.data.set_motor_velocity(axis, -rate, 1e6).set_motor_max_force(axis, 1e6);
        }
    }

    /// How deep each part is inside a car, m.
    #[cfg(test)]
    pub(crate) fn inside_a_car(&self, physics: &PhysicsWorld) -> [f32; PARTS] {
        self.colliders.map(|own| {
            let part = &physics.colliders[own];
            let cars = physics.colliders.iter().filter(|(_, c)| c.collision_groups().memberships.contains(layer::VEHICLE));
            cars.filter_map(|(_, car)| parry::query::contact(part.position(), part.shape(), car.position(), car.shape(), 0.0).ok()?).fold(0.0f32, |deep, hit| deep.max(-hit.dist))
        })
    }

    /// How far past its range any joint is, rad.
    #[cfg(test)]
    pub(crate) fn past_range(&self, physics: &PhysicsWorld) -> [f32; PARTS] {
        let s = self.stance(physics);
        std::array::from_fn(|part| {
            if part == PELVIS {
                return 0.0;
            }
            let now = self.joints[part].angles(s.turns[PARENT[part]], s.turns[part]);
            (0..3).fold(0.0f32, |most, k| most.max(self.joints[part].range[k][0] - now[k]).max(now[k] - self.joints[part].range[k][1]))
        })
    }
}

/// Someone getting up again. Nothing here is physics: the capsule stands in their place, as tall as
/// they are by now.
pub(crate) struct Rise {
    pub(crate) figure: Figure,
    lying: Stance,
    /// Where they come to stand, and which way they face.
    pub(crate) place: Vector,
    pub(crate) yaw: f32,
    /// On their back they sit up first, else they go to hands and knees.
    on_back: bool,
    pub(crate) steps: u32,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Turns of the parts from standing straight with hanging arms, forward lean and all, as degrees
/// about the axis across the body: pelvis, trunk, head, upper arm, forearm, thigh, shin, foot.
/// Within [`RANGE`]. Estimates from how people get up: over sitting or hands and knees, a crouch.
const SITTING: [f32; 8] = [-20.0, 5.0, 10.0, 45.0, 20.0, -125.0, -30.0, 0.0];
const ON_ALL_FOURS: [f32; 8] = [60.0, 68.0, 40.0, -18.0, -40.0, -8.0, 100.0, 148.0];
const CROUCHED: [f32; 8] = [25.0, 45.0, 15.0, -35.0, -65.0, -90.0, 28.0, 10.0];
const UPRIGHT: [f32; 8] = [0.0, 0.0, 0.0, 0.0, -8.0, 0.0, 0.0, 0.0];

impl Rise {
    /// From how they lie. `free` says whether someone can stand at a place, and on what ground.
    pub(crate) fn new(figure: Figure, lying: Stance, free: impl Fn(Vector) -> Option<Vector>) -> Option<Self> {
        let flat = |v: Vector| Vector::new(v.x, 0.0, v.z);
        let on_back = (lying.turns[TRUNK] * Vector::Z).y > 0.0;
        // Up along the spine: they sit up facing their feet, or kneel facing past their head.
        let spine = flat(lying.turns[TRUNK] * Vector::Y);
        let ahead = if on_back { -spine } else { spine }.normalize_or(flat(lying.turns[PELVIS] * Vector::Z).normalize_or(Vector::Z));
        let yaw = ahead.x.atan2(ahead.z);
        let mut rise = Self { figure, lying, place: Vector::ZERO, yaw, on_back, steps: 0 };
        // Their feet go where sitting or kneeling puts them; if someone cannot stand there, beside it.
        let first = if on_back { -rise.pelvis_from_feet(&SITTING) } else { ahead * (0.1 * figure.height()) };
        let from = lying.pelvis + flat(first);
        for reach in [0.0, 0.5, 1.0, 1.6] {
            let ways = if reach > 0.0 { 8 } else { 1 };
            for k in 0..ways {
                let to = Rotation::from_rotation_y(yaw + k as f32 * std::f32::consts::FRAC_PI_4) * Vector::Z * reach;
                if let Some(place) = free(from + to) {
                    rise.place = place;
                    return Some(rise);
                }
            }
        }
        None
    }

    fn key(&self, key: &[f32; 8]) -> [Rotation; PARTS] {
        let way = Rotation::from_rotation_y(self.yaw);
        std::array::from_fn(|part| {
            let k = match part {
                0..=2 => part,
                3..=6 => 3 + (part - 3) % 2,
                _ => 5 + (part - 7) % 3,
            };
            way * Rotation::from_rotation_x(key[k].to_radians()) * self.figure.hung(part).inverse()
        })
    }

    /// The pelvis over the middle of the ankles in a key pose, level.
    fn pelvis_from_feet(&self, key: &[f32; 8]) -> Vector {
        let at = self.figure.places(&Stance { pelvis: Vector::ZERO, turns: self.key(key) });
        -(at[LEG[0] + 2] + at[LEG[1] + 2]) * 0.5 * Vector::new(1.0, 0.0, 1.0)
    }

    pub(crate) fn done(&self) -> bool {
        self.seconds() >= RISE_S.iter().sum::<f32>()
    }

    fn seconds(&self) -> f32 {
        self.steps as f32 * crate::tuning::FIXED_STEP_S as f32
    }

    pub(crate) fn stance(&self) -> Stance {
        let first = if self.on_back { &SITTING } else { &ON_ALL_FOURS };
        let level = Vector::new(1.0, 0.0, 1.0);
        // Hands and knees: the pelvis stays where they lay, and the feet come up beneath it.
        let first_at = if self.on_back { self.place * level + self.pelvis_from_feet(first) } else { (self.place * level) - Rotation::from_rotation_y(self.yaw) * Vector::Z * (0.1 * self.figure.height()) };
        let keys = [
            (self.lying.turns, self.lying.pelvis * level),
            (self.key(first), first_at),
            (self.key(&CROUCHED), self.place * level + self.pelvis_from_feet(&CROUCHED)),
            (self.key(&UPRIGHT), self.place * level + self.pelvis_from_feet(&UPRIGHT)),
        ];
        let mut t = self.seconds();
        let mut k = 0;
        while k < 2 && t > RISE_S[k] {
            t -= RISE_S[k];
            k += 1;
        }
        let w = smooth(t / RISE_S[k]);
        let turns = std::array::from_fn(|part| keys[k].0[part].slerp(keys[k + 1].0[part], w));
        let mut stance = Stance { pelvis: keys[k].1.lerp(keys[k + 1].1, w), turns };
        // The lowest part rests on the ground, from however they lay (over a kerb, say).
        let lay = self.lying.pelvis.y - (self.place.y - self.figure.lowest(&Stance { pelvis: Vector::ZERO, turns: self.lying.turns }));
        let left = if k == 0 { lay * (1.0 - w) } else { 0.0 };
        stance.pelvis.y = self.place.y - self.figure.lowest(&Stance { pelvis: Vector::ZERO, turns: stance.turns }) + left;
        stance
    }

    pub(crate) fn resumed(&self) -> f32 {
        smooth((self.seconds() - RISE_S.iter().sum::<f32>()) / RESUME_S + 1.0)
    }

    /// How tall they are by now, as a share.
    pub(crate) fn tall(&self) -> f32 {
        let s = self.stance();
        let top = self.figure.places(&s)[HEAD] + s.turns[HEAD] * (self.figure.end[HEAD] - self.figure.joint[HEAD]);
        ((top.y - self.place.y) / self.figure.height()).clamp(0.0, 1.0)
    }
}

/// Whether someone `scale` of a grown person's size who lies at `lies` can stand at `at` (give or
/// take a kerb), with nothing between, and on what ground.
pub(crate) fn room_to_stand(world: &CollisionWorld, lies: Vector, at: Vector, scale: f32) -> Option<Vector> {
    use crate::tuning::capsule;
    let solid = layer::WORLD | layer::VEHICLE | layer::BOAT;
    let over = |v: Vector| glam::DVec3::new(f64::from(v.x), f64::from(lies.y) + 0.35, f64::from(v.z));
    let way = over(at) - over(lies);
    if way.length() > 0.01 && world.raycast(over(lies), way.normalize(), way.length(), solid, None).is_some() {
        return None;
    }
    let from = glam::DVec3::new(f64::from(at.x), f64::from(at.y) + 0.5, f64::from(at.z));
    let hit = world.raycast(from, glam::DVec3::NEG_Y, 1.4, layer::WORLD | layer::STREET | layer::BOAT, None)?;
    if hit.normal.y < capsule::MAX_SLOPE_DEGREES.to_radians().cos() {
        return None;
    }
    let ground = Vector::new(at.x, (from.y - hit.distance) as f32, at.z);
    let (radius, half) = (capsule::RADIUS_M as f32 * scale, capsule::HALF_HEIGHT_M as f32 * scale);
    // Clear of the ground they stand on and of a kerb beside it.
    let lift = 0.2;
    let body = Capsule::new_y(half - 0.5 * lift, radius);
    let middle = ground + Vector::Y * (radius + half + 0.5 * lift);
    let filter = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, solid, InteractionTestMode::And));
    let clear = world.physics.intersect_shape(Pose::from_translation(middle), &body, filter).next().is_none();
    clear.then_some(ground)
}

#[cfg(test)]
mod tests;
