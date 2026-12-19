//! Passenger movement in the rigid frame of one train car. The caller supplies
//! the car pose, timestep and signed leaf position from the same service sample.
//! +Z runs toward the nose, +Y is height above the running rail. Shell, seat
//! and stair datums follow scripts/blender-subway/build_trains.py (assemble,
//! saloon, seats and interdeck). Distances here are car metres, never map scale.

use glam::DVec3;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    BartCab,
    BartCoach,
    Muni,
    CaltrainCab,
    CaltrainCoach,
}

const UPPER: f64 = 2.70;
// A ramp through the *centres* of the ten treads. At the first tread
// centre (7.43 m) feet are one riser above the lower deck.
const FIRST_STEP: f64 = 7.43 - 0.203;
const LANDING: f64 = FIRST_STEP + 10. * 0.203;
const NEWEL: f64 = 7.315;
const TOP_POST: f64 = 9.369;
// In narrow gangways and doors the player turns shoulders to pass. This is
// the effective half-width of a passenger, not the outdoor physics capsule.
const BODY: f64 = 0.20;
const SHELL: f64 = 0.105;
const JAMB: f64 = 0.02;
const SEPARATION: f64 = 2. * BODY;
const POST_RADIUS: f64 = 0.022;

#[derive(Clone, Copy, Debug)]
pub struct Seat {
    /// Actor root on the floor. The sitting clip places hips 11 cm aft.
    pub feet: DVec3,
    pub facing: DVec3,
}

impl Seat {
    fn transverse(x: f64, y: f64, z: f64, forward: f64) -> Self {
        Self {
            feet: DVec3::new(x, y, z + 0.11 * forward),
            facing: DVec3::Z * forward,
        }
    }

    fn blocks(self, p: DVec3) -> bool {
        let d = p - self.feet;
        if d.y.abs() > 0.15 || d.z.abs() > 0.70 {
            return false;
        }
        if self.facing.x != 0. {
            // Longitudinal bench, with its continuous kick rail underneath.
            d.z.abs() < 0.234 + BODY && d.x * self.facing.x < 0.18 + BODY
        } else {
            let along = d.z * self.facing.z;
            d.x.abs() < 0.225 + BODY && (-0.47 - BODY..0.125 + BODY).contains(&along)
        }
    }
}

impl Layout {
    pub fn for_car(tier: usize, cab: bool) -> Self {
        match (tier, cab) {
            (0, true) => Self::BartCab,
            (0, false) => Self::BartCoach,
            (1, _) => Self::Muni,
            (2, true) => Self::CaltrainCab,
            (2, false) => Self::CaltrainCoach,
            _ => panic!("unknown rail fleet {tier}"),
        }
    }

    pub fn doors(self) -> &'static [f64] {
        match self {
            Self::BartCab | Self::BartCoach => &[-7.202, 0., 7.202],
            Self::Muni => &[-8.72, -2.256, 2.256, 8.72],
            _ => &[-6.16, 4.11],
        }
    }

    pub fn floor(self) -> f64 {
        match self {
            Self::BartCab | Self::BartCoach => 0.9906,
            Self::Muni => 0.8636,
            _ => 0.55,
        }
    }

    pub fn half_width(self) -> f64 {
        match self {
            Self::BartCab | Self::BartCoach => 1.6002,
            Self::Muni => 1.325,
            _ => 1.4985,
        }
    }

    fn ends(self) -> (f64, f64) {
        match self {
            Self::BartCab => (-10.295, 9.299),
            Self::BartCoach => (-10.295, 10.295),
            Self::Muni => (-9.332, 9.332),
            Self::CaltrainCab => (-13.3745, 9.9055),
            Self::CaltrainCoach => (-12.182, 12.182),
        }
    }

    fn double_deck(self) -> bool {
        matches!(self, Self::CaltrainCab | Self::CaltrainCoach)
    }

    fn coupling(self, end: f64) -> Option<f64> {
        match self {
            Self::CaltrainCab if end < 0. => Some(27.495 / 2.),
            Self::CaltrainCoach => Some(25.11 / 2.),
            _ => None,
        }
    }

    fn door_half(self, z: f64) -> f64 {
        if self == Self::Muni && z.abs() > 7. {
            0.34
        } else {
            0.68
        }
    }

    /// Upright beside each opening, 119 mm beyond the 34 mm door jamb.
    fn post(self, side: f64, z: f64) -> f64 {
        if self.double_deck() && side > 0. && z < -6.16 {
            // Recessed to give the rear stair approach shoulder clearance.
            1.10
        } else {
            self.half_width() - 0.673
        }
    }

    // The aisle upright leaves 786 mm clear to the transverse row.
    fn aisle_post(self) -> Option<DVec3> {
        matches!(self, Layout::BartCab | Layout::BartCoach)
            .then(|| DVec3::new(-0.25, self.floor(), 1.00))
    }

    fn uprights(self, z: f64, range: f64, mut visit: impl FnMut(f64, f64)) {
        if let Some(p) = self.aisle_post() {
            visit(p.x, p.z);
        }
        for &door in self.doors() {
            let span = self.door_half(door) + 0.153;
            if (z - door).abs() > span + range {
                continue;
            }
            for at in [door - span, door + span] {
                for side in [-1., 1.] {
                    visit(side * self.post(side, at), at);
                }
            }
        }
    }

    fn nearest_door(self, z: f64) -> f64 {
        *self
            .doors()
            .iter()
            .min_by(|&&a, &&b| (a - z).abs().total_cmp(&(b - z).abs()))
            .unwrap()
    }

    fn in_opening(self, z: f64) -> bool {
        let at = self.nearest_door(z);
        (z - at).abs() <= self.door_half(at) - BODY - JAMB
    }

    /// The caller checks that this stop actually has a boarding surface.
    /// Street-level Muni and the low Caltrain platforms have a step up.
    pub fn can_board(self, local_feet: DVec3, door: f64) -> bool {
        let side = local_feet.x * door.signum() - self.half_width();
        let step = match self {
            Self::Muni => self.floor(),
            Self::CaltrainCab | Self::CaltrainCoach => 0.55 - 0.2032,
            _ => 0.,
        };
        door.abs() >= 0.999
            && (-0.15..=1.2).contains(&side)
            && (self.floor() - step - 0.16..=self.floor() + 0.16).contains(&local_feet.y)
            && self.in_opening(local_feet.z)
    }

    /// Start at the inner edge of the selected threshold after can_board.
    pub fn board(self, door: f64, z: f64) -> CarWalk {
        let at = self.nearest_door(z);
        let clearance = self.door_half(at) - BODY - JAMB;
        let feet = DVec3::new(
            door.signum() * (self.half_width() - SHELL - BODY),
            self.floor(),
            z.clamp(at - clearance, at + clearance),
        );
        CarWalk::new(self, feet)
    }

    /// Stable indices within a car. Shared between queries and collision
    /// tests so no seat geometry is allocated in the movement loop.
    pub fn seats(self) -> &'static [Seat] {
        static SEATS: [OnceLock<Vec<Seat>>; 5] = [const { OnceLock::new() }; 5];
        SEATS[self as usize].get_or_init(|| self.build_seats())
    }

    fn build_seats(self) -> Vec<Seat> {
        let mut seats = Vec::new();
        for s in [-1., 1.] {
            if self.double_deck() {
                // Low saloon, port pair beyond the vestibule, and upper deck.
                // The lower starboard bay is the approach to the front stair.
                for (lo, hi, n, y) in [
                    (-5.446, 3.396, 9, self.floor()),
                    (4.824, 7.52, 2, self.floor()),
                    (-7.52, 7.52, 15, UPPER),
                ] {
                    if lo > 0. && s > 0. {
                        continue;
                    }
                    for row in 0..n {
                        let z = lo + (hi - lo) * (row as f64 + 0.5) / n as f64;
                        for x in [0.6395, 1.1215] {
                            seats.push(Seat::transverse(
                                s * x,
                                y,
                                z,
                                if z < 0. { 1. } else { -1. },
                            ));
                        }
                    }
                }
                continue;
            }
            let (mut lo, end) = self.ends();
            for hi in self
                .doors()
                .iter()
                .map(|&z| z - self.door_half(z) - 0.034)
                .chain([end])
            {
                let span = hi - lo;
                let mid = (hi + lo) * 0.5;
                if self == Self::Muni && lo < 0. && hi > 0. {
                    for x in [0.539, 0.995] {
                        seats.push(Seat::transverse(x * s, self.floor(), s * 0.987, s));
                    }
                } else if self != Self::Muni && span > 5. && hi * s > 0. {
                    // The pair nearest the rear side of the centre door
                    // gives way to the wheelchair bay in both BART cars.
                    for row in -2..=2 {
                        if s < 0. && row == 2 {
                            continue;
                        }
                        // The first priority pair faces the next pair.
                        // Allow the opposing riders 300 mm extra knee room.
                        let facing = if s > 0. && row == -2 { 1. } else { -s };
                        let z = mid + row as f64 * 0.926 + if facing < 0. { 0.30 } else { 0. };
                        for x in [0.7832, 1.2612] {
                            seats.push(Seat::transverse(x * s, self.floor(), z, facing));
                        }
                    }
                } else if span >= 1.1 {
                    let count = ((span - 0.273) / 0.472).floor() as i32;
                    // Reserve the three facing wall-seat positions for
                    // the opposite bay, without respacing the rest of the row.
                    let reserved = if self != Self::Muni && span > 5. && s > 0. && hi < 0. {
                        3
                    } else {
                        0
                    };
                    for i in 0..count - reserved {
                        seats.push(Seat {
                            feet: DVec3::new(
                                s * (self.half_width() - 0.495),
                                self.floor(),
                                mid + (i as f64 + 0.5 - count as f64 * 0.5) * 0.468,
                            ),
                            facing: -s * DVec3::X,
                        });
                    }
                }
                let z = self.nearest_door(hi);
                lo = z + self.door_half(z) + 0.034;
            }
        }
        seats
    }

    // Continuous foot support across the ten KISS treads. A handrail closes
    // the well at its low end on the upper deck. Descent starts only from
    // the high landing, never by crossing the guard from the upper aisle.
    fn support(self, from: DVec3, x: f64, z: f64) -> Option<f64> {
        if !self.double_deck() {
            return Some(self.floor());
        }
        let end = z.abs();
        let stair_lane = (0.322 + BODY + 0.022..=1.207 - BODY - 0.022).contains(&x);
        let upstairs = from.y >= UPPER;
        let descending = upstairs && from.z.abs() >= LANDING && stair_lane;
        if end >= TOP_POST + BODY + 0.022 {
            return Some(UPPER);
        }
        if end >= FIRST_STEP && stair_lane && (!upstairs || descending) {
            let t = ((end - FIRST_STEP) / (LANDING - FIRST_STEP)).min(1.);
            return Some(self.floor() + (UPPER - self.floor()) * t);
        }
        if upstairs {
            return (end < NEWEL - BODY - 0.022 || x <= 0.322 - BODY - 0.022).then_some(UPPER);
        }
        (end < FIRST_STEP).then_some(self.floor())
    }

    fn walkable(self, p: DVec3, door: f64) -> bool {
        let (lo, hi) = self.ends();
        let bulkhead = if self.double_deck() { 0.09 } else { 0.10 };
        if p.z < lo + bulkhead + BODY || p.z > hi - bulkhead - BODY {
            return p.y == UPPER && p.x.abs() <= 0.53 - BODY && self.coupling(p.z).is_some();
        }
        let x = p.x.abs();
        let z = p.z.abs();
        if x > self.half_width() - SHELL - BODY
            && !(p.y == self.floor()
                && door.abs() >= 0.999
                && p.x * door > 0.
                && self.in_opening(p.z))
        {
            return false;
        }
        if p.y == self.floor() {
            if self.double_deck()
                && [0.322, 1.207]
                    .iter()
                    .any(|&post| (p.x - post).hypot(z - NEWEL) < BODY + 0.022)
            {
                return false;
            }
            if self
                .aisle_post()
                .is_some_and(|axis| p.distance_squared(axis) < (BODY + POST_RADIUS).powi(2))
            {
                return false;
            }
            // Stanchion and the horizontal return between it and the wall.
            if x > self.post(p.x, p.z) - BODY - 0.042
                && self
                    .doors()
                    .iter()
                    .any(|&at| ((p.z - at).abs() - self.door_half(at) - 0.153).abs() < BODY + 0.042)
            {
                return false;
            }
            if matches!(self, Self::BartCab | Self::BartCoach)
                && x * x + (z - 6.60).powi(2) < (BODY + 0.18).powi(2)
            {
                return false;
            }
            if self == Self::Muni && z < 0.56 + BODY && x > 0.956 - BODY {
                return false;
            }
        }
        !self.seats().iter().any(|seat| seat.blocks(p))
    }
}

/// Blend the existing station bench clips. Rising runs from progress 1 to 0.
#[derive(Clone, Copy, Debug)]
pub struct SeatPose {
    pub progress: f64,
    pub rising: bool,
    pub facing: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct Transfer {
    seat: Seat,
    start: DVec3,
    row: DVec3,
    turn: DVec3,
    start_facing: DVec3,
    elapsed: f64,
    rising: bool,
}

const SIT: f64 = 0.70;
const RISE: f64 = 0.65;

fn ease(t: f64) -> f64 {
    let u = t.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

impl Transfer {
    fn new(seat: Seat, start: DVec3, look: DVec3) -> Self {
        // Align with the legroom in front of a pair before sidestepping to
        // a window. A straight interpolation would cut across the aisle seat.
        let transverse = seat.facing.z != 0.;
        let turn = seat.feet + seat.facing * if transverse { 0.285 } else { 0.44 };
        let row = DVec3::new(start.x, start.y, turn.z);
        Self {
            seat,
            start,
            row,
            turn,
            start_facing: if look == DVec3::ZERO {
                seat.facing
            } else {
                look
            },
            elapsed: 0.,
            rising: false,
        }
    }

    fn clears(self, p: DVec3, distance: f64) -> bool {
        let path = [self.start, self.row, self.turn, self.seat.feet];
        path.windows(2).all(|pair| {
            let d = pair[1] - pair[0];
            let t = ((p - pair[0]).dot(d) / d.length_squared().max(1e-9)).clamp(0., 1.);
            p.distance_squared(pair[0] + d * t) >= distance * distance
        })
    }

    fn clear(self, occupied: &[DVec3]) -> bool {
        occupied
            .iter()
            .all(|&p| (p.y - self.start.y).abs() > 0.6 || self.clears(p, SEPARATION))
    }

    fn approach(self) -> f64 {
        // Transit time for a short shuffle at walking pace.
        ((self.start.distance(self.row) + self.row.distance(self.turn)) / 1.45).max(0.32)
    }

    fn pose(self) -> (DVec3, SeatPose) {
        let approach = self.approach();
        let (arrive, progress) = if self.rising {
            (
                1. - (self.elapsed - RISE) / approach,
                1. - self.elapsed / RISE,
            )
        } else {
            (self.elapsed / approach, (self.elapsed - approach) / SIT)
        };
        let progress = progress.clamp(0., 1.);
        let arrive = ease(arrive);
        let pos = if progress > 0. {
            self.turn.lerp(self.seat.feet, ease(progress))
        } else {
            let a = self.start.distance(self.row);
            let b = self.row.distance(self.turn);
            let u = arrive * (a + b);
            if u < a {
                self.start.lerp(self.row, u / a)
            } else {
                self.row
                    .lerp(self.turn, ((u - a) / b.max(1e-9)).clamp(0., 1.))
            }
        };
        let from = self.start_facing;
        let to = self.seat.facing;
        let yaw = from.cross(to).y.atan2(from.dot(to)) * arrive;
        let facing = glam::DQuat::from_rotation_y(yaw) * from;
        (
            pos,
            SeatPose {
                progress,
                rising: self.rising,
                facing,
            },
        )
    }
}

/// Movement is evaluated in car space even if the car has moved kilometres,
/// turned or reversed. World-space grounding would incorrectly snap the
/// passenger to the street when passing beneath it.
#[derive(Clone, Debug)]
pub struct CarWalk {
    layout: Layout,
    feet: DVec3,
    look: DVec3,
    transfer: Option<Transfer>,
}

impl CarWalk {
    /// Start from a standing point on a deck. Invalid horizontal starting
    /// positions fall back to the aisle or central vestibule on that deck.
    pub fn new(layout: Layout, local_feet: DVec3) -> Self {
        let y = if layout.double_deck() && local_feet.y >= UPPER - 0.05 {
            UPPER
        } else {
            layout.floor()
        };
        let mut p = local_feet.with_y(y);
        let valid = |p: DVec3| {
            p.is_finite() && layout.walkable(p, 0.) && layout.support(p, p.x, p.z) == Some(y)
        };
        if !valid(p) {
            p.x = 0.;
        }
        if !valid(p) {
            p.z = 0.;
        }
        Self {
            layout,
            feet: p,
            look: DVec3::ZERO,
            transfer: None,
        }
    }

    pub fn feet(&self) -> DVec3 {
        self.feet
    }

    /// Local look direction for picking a specific seat from the aisle.
    pub fn look(&mut self, local_forward: DVec3) {
        self.look = local_forward.with_y(0.).normalize_or_zero();
    }

    pub fn seat_pose(&self) -> Option<SeatPose> {
        self.transfer.map(|t| t.pose().1)
    }

    pub fn is_seated(&self) -> bool {
        self.transfer
            .is_some_and(|t| !t.rising && t.elapsed >= t.approach() + SIT)
    }

    /// Reserved from the first step toward a seat until clear of the row.
    pub fn reserved(&self) -> Option<DVec3> {
        self.transfer.map(|t| t.seat.feet)
    }

    pub fn at_threshold(&self) -> bool {
        self.feet.x.abs() > self.layout.half_width() - SHELL - BODY
    }

    /// A trailing camera would hit the interdeck slab in this corridor.
    pub fn on_stairs(&self) -> bool {
        self.layout.double_deck()
            && self.feet.x > 0.322
            && (FIRST_STEP..TOP_POST + BODY + 0.022).contains(&self.feet.z.abs())
    }

    /// Centre of a reachable vertical grip, in metres in the car frame.
    /// The handle is selected by the torso direction, independent of free look.
    pub fn right_grip(&self, facing: DVec3, height: f64) -> Option<DVec3> {
        if self.feet.y != self.layout.floor() || self.transfer.is_some() || self.at_threshold() {
            return None;
        }
        let forward = facing.with_y(0.).normalize_or_zero();
        let right = forward.cross(DVec3::Y);
        let mut best = None;
        let mut error = f64::INFINITY;
        let mut try_rod = |x, z| {
            let axis = DVec3::new(x, self.feet.y + (0.84 * height + 0.07).clamp(1.35, 1.60), z);
            let delta = axis - self.feet;
            let ahead = delta.dot(forward);
            let across = delta.dot(right);
            // Leave room for the wrist behind the shaft and keep the elbow
            // bent. The right shoulder is about 18 cm from the centre line.
            if !(0.21..=0.59).contains(&across)
                || !(0.23..=0.54).contains(&ahead)
                || (across - 0.18).hypot(ahead) > 0.56
            {
                return;
            }
            let score = (across - 0.36).powi(2) + (ahead - 0.4).powi(2);
            if score < error {
                best = Some(axis);
                error = score;
            }
        };
        self.layout.uprights(self.feet.z, 0.82, &mut try_rod);
        // At hand height the three BART grab bars are separate, on a
        // 157 mm pitch circle. Reaching for their centre grasps empty air.
        if matches!(self.layout, Layout::BartCab | Layout::BartCoach) {
            for z in [-6.60, 6.60] {
                let dz = 0.157 * 3f64.sqrt() / 2.;
                try_rod(0.157, z);
                try_rod(-0.0785, z - dz);
                try_rod(-0.0785, z + dz);
            }
        }
        best
    }

    /// Distance to the shell behind the rider, allowing for the near plane.
    /// Both ends and the car width vary by fleet and cab orientation.
    pub fn camera_back(&self, eye: DVec3, direction: DVec3, back: f64) -> f64 {
        self.camera_space(eye, direction, back, None)
    }

    /// Remaining shoulder offset during a seat transfer. Follow the walking
    /// phase in both directions, finishing before the sitting clip lowers the
    /// eye. The limit on short steps keeps a near seat from causing a cut.
    pub fn seat_camera_reach(&self) -> f64 {
        let Some(t) = self.transfer else { return 1. };
        let approach = t.approach();
        let elapsed = if t.rising {
            RISE + approach - t.elapsed
        } else {
            t.elapsed
        };
        1. - ease(elapsed / approach.max(0.56))
    }

    /// Sweep the entire over-shoulder offset, including its lateral component.
    /// Keep the geometric limit independent of the seat animation clock.
    pub fn shoulder_back(&self, eye: DVec3, direction: DVec3, back: f64, people: &[DVec3]) -> f64 {
        let mut room = self.camera_space(eye, direction, back, Some(people));
        if self.layout.double_deck() {
            let z = self.feet.z.abs();
            let gap = (0.322 - self.feet.x)
                .max(FIRST_STEP - z)
                .max(z - TOP_POST - BODY - 0.022);
            room = room.min(back * ease(gap / 0.38));
        }
        room
    }

    fn camera_space(
        &self,
        eye: DVec3,
        direction: DVec3,
        mut back: f64,
        people: Option<&[DVec3]>,
    ) -> f64 {
        let half = self.layout.half_width() - SHELL - 0.12;
        let (rear, front) = self.layout.ends();
        for (p, v, a, b) in [
            (eye.x, direction.x, -half, half),
            (eye.z, direction.z, rear + 0.20, front - 0.20),
        ] {
            if v.abs() > 0.001 {
                back = back.min(((if v > 0. { b } else { a }) - p) / v);
            }
        }
        // Clip the camera's sweep against the same uprights that bound a
        // walk. The lower vestibule posts do not extend to the upper deck.
        let d = direction.with_y(0.).normalize_or_zero();
        let range = back + 0.40;
        let mut post = |x, z, radius: f64| {
            let offset = DVec3::new(x - eye.x, 0., z - eye.z);
            let along = offset.dot(d);
            if along <= 0. || along > range {
                return;
            }
            let perpendicular = (offset - d * along).length_squared();
            if people.is_some() {
                // A hard ray/cylinder test jumps the full boom length at
                // tangency. Compress gradually over the last 24 cm before
                // contact, bounded by the rider's own clearance to the post.
                let falloff = (offset.length() - radius).clamp(0.001, 0.24);
                let t = ease((perpendicular.sqrt() - radius) / falloff);
                let limit = (along - radius).max(0.).min(back);
                back = limit + (back - limit) * t;
            } else if perpendicular < radius * radius {
                back = back.min(along - (radius * radius - perpendicular).sqrt());
            }
        };
        if self.feet.y == self.layout.floor() {
            if matches!(self.layout, Layout::BartCab | Layout::BartCoach) {
                for z in [-6.60, 6.60] {
                    post(0., z, 0.26);
                }
            }
            self.layout.uprights(eye.z, range, |x, z| post(x, z, 0.14));
        }
        if let Some(people) = people {
            for &p in people {
                if (p.y - self.feet.y).abs() < 0.50 && (p.z - eye.z).abs() <= range {
                    post(p.x, p.z, 0.19);
                }
            }
        }
        back.max(0.)
    }

    /// Local end sign when reaching a coupled upper-deck passage. The
    /// caller must resolve the next car in this same consist and trip.
    pub fn gangway(&self) -> Option<f64> {
        let z = self.feet.z;
        let half = self.layout.coupling(z)?;
        (self.feet.y == UPPER && z.abs() >= half).then_some(z.signum())
    }

    /// Change support at the shared coupling plane. Same-sign ends join
    /// with opposite orientations, e.g. the consist's reversed trailing cab.
    pub fn cross_to(&self, next: Layout, entry_end: f64) -> Option<Self> {
        let end = self.gangway()?;
        if entry_end.abs() != 1. {
            return None;
        }
        let beyond = self.feet.z.abs() - self.layout.coupling(end)?;
        let z = entry_end * (next.coupling(entry_end)? - beyond);
        let turn = -end * entry_end;
        let mut car = Self::new(next, DVec3::new(turn * self.feet.x, UPPER, z));
        car.look = turn * self.look;
        Some(car)
    }

    fn choose(&self, occupied: &[DVec3]) -> Option<Transfer> {
        if self.transfer.is_some() || self.at_threshold() {
            return None;
        }
        let mut best = None;
        let mut score = f64::INFINITY;
        for &seat in self.layout.seats() {
            let delta = seat.feet - self.feet;
            if delta.y.abs() > 0.001 || delta.z.abs() > 0.86 || delta.x.abs() > 1.44 {
                continue;
            }
            let aim = self.look.dot(delta.normalize_or_zero());
            if self.look != DVec3::ZERO && aim < 0.5 {
                continue;
            }
            // Looking at the window seat can select it over the nearer aisle
            // seat. Without an explicit look vector, use the closest free one.
            let cost = delta.length_squared() * 0.002 - aim;
            if cost >= score {
                continue;
            }
            let transfer = Transfer::new(seat, self.feet, self.look);
            if self
                .layout
                .aisle_post()
                .is_none_or(|p| transfer.clears(p, BODY + POST_RADIUS))
                && transfer.clear(occupied)
            {
                score = cost;
                best = Some(transfer);
            }
        }
        best
    }

    pub fn can_sit(&self, occupied: &[DVec3]) -> bool {
        self.choose(occupied).is_some()
    }

    /// At a stop the other passenger can move into a stationary player's
    /// space. Yield a small step, never through a fixture or out of the car.
    fn yield_to_rider(&mut self, dt: f64, occupied: &[DVec3]) {
        for &q in occupied {
            let away = self.feet - q;
            let distance = away.length();
            if distance >= SEPARATION || self.feet.y != self.layout.floor() {
                continue;
            }
            let outward = away.with_y(0.).normalize_or(DVec3::Z);
            for direction in [outward, DVec3::Z, DVec3::NEG_Z] {
                let p = self.feet + direction * (SEPARATION - distance).min(1.8 * dt).min(0.04);
                if self.layout.walkable(p, 0.)
                    && self.layout.support(self.feet, p.x, p.z) == Some(p.y)
                    && occupied.iter().all(|&other| {
                        p.distance_squared(other)
                            >= self
                                .feet
                                .distance_squared(other)
                                .min(SEPARATION * SEPARATION)
                    })
                {
                    self.feet = p;
                    break;
                }
            }
        }
    }

    /// Advance by the caller's simulation dt. Velocity is car-local m/s.
    /// Interact is a press edge, occupied contains local passenger roots.
    /// Returns true only on an outward crossing of an open platform door.
    pub fn step(
        &mut self,
        dt: f64,
        velocity: DVec3,
        door: f64,
        interact: bool,
        occupied: &[DVec3],
    ) -> bool {
        if dt <= 0. || !dt.is_finite() {
            return false;
        }
        if interact {
            if self.transfer.is_none() {
                self.transfer = self.choose(occupied);
            } else if self.is_seated()
                && let Some(t) = &mut self.transfer
                && t.clear(occupied)
            {
                t.rising = true;
                t.elapsed = 0.;
            }
        }
        if let Some(t) = &mut self.transfer {
            t.elapsed += dt;
            self.feet = t.pose().0;
            if t.rising && t.elapsed >= RISE + t.approach() {
                self.feet = t.start;
                self.transfer = None;
            }
            return false;
        }
        if self.at_threshold() && !(door.abs() >= 0.999 && door * self.feet.x > 0.) {
            // Never permit a late crossing after the latching interlock.
            self.feet.x = self.feet.x.signum() * (self.layout.half_width() - SHELL - BODY);
        }
        self.yield_to_rider(dt, occupied);
        let movement = velocity.with_y(0.) * dt;
        if !movement.is_finite() || movement == DVec3::ZERO {
            return false;
        }
        // Bound each sweep well below the smallest post or seat envelope.
        // Slide along obstructions, including the car side between doors.
        // The KISS cab's tight upper landing has 24.5 mm to spare when
        // rounding the post. A coarser step could skip the turning point.
        let n = (movement.abs().max_element() / 0.02).ceil().max(1.);
        let delta = movement / n;
        for _ in 0..(n as usize) {
            let before = self.feet;
            for axis in [DVec3::X, DVec3::Z] {
                let mut p = self.feet + delta * axis;
                if p == self.feet {
                    continue;
                }
                let Some(y) = self.layout.support(self.feet, p.x, p.z) else {
                    continue;
                };
                p.y = y;
                if !self.layout.walkable(p, door) {
                    continue;
                }
                // A rider may have entered our space. Allow separation, but
                // never let the player push through another passenger.
                if occupied.iter().any(|&q| {
                    p.distance_squared(q) < SEPARATION * SEPARATION
                        && p.distance_squared(q) < self.feet.distance_squared(q)
                }) {
                    continue;
                }
                self.feet = p;
                if p.x.abs() >= self.layout.half_width() {
                    return true;
                }
                if self.gangway().is_some() {
                    return false;
                }
            }
            if self.feet == before {
                break;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Layout::*;

    const FLEET: [Layout; 5] = [BartCab, BartCoach, Muni, CaltrainCab, CaltrainCoach];

    fn stroll(w: &mut CarWalk, delta: DVec3) {
        assert!(!w.step(1., delta, 0., false, &[]));
    }

    fn interact(w: &mut CarWalk, people: &[DVec3]) {
        assert!(!w.step(1. / 60., DVec3::ZERO, 0., true, people));
    }

    #[test]
    fn rail_seat_prompt_only_targets_a_visible_row() {
        let mut w = CarWalk::new(BartCab, DVec3::new(0., 0., -9.65));
        w.look(DVec3::NEG_Z);
        assert!(!w.can_sit(&[]));
        w.look(DVec3::X);
        assert!(w.can_sit(&[]));
        interact(&mut w, &[]);
        assert!(w.reserved().unwrap().x > 0.);
    }

    #[test]
    fn rail_follow_camera_clears_posts_and_stays_active_in_long_cars() {
        let bart = CarWalk::new(BartCab, DVec3::ZERO);
        assert!(bart.camera_back(DVec3::Z * 7.20, DVec3::NEG_Z, 1.14) < 0.4);
        assert_eq!(bart.camera_back(DVec3::Z * 1.30, DVec3::NEG_Z, 1.14), 1.14);
        let tram = CarWalk::new(Muni, DVec3::ZERO);
        assert!(tram.camera_back(DVec3::Z * 3.089, DVec3::X, 1.14) < 0.55);
        let train = CarWalk::new(CaltrainCoach, DVec3::Y * UPPER);
        assert_eq!(train.camera_back(DVec3::Z * 4.943, DVec3::X, 1.14), 1.14);
        assert_eq!(train.camera_back(DVec3::Z * 10., DVec3::Z, 1.14), 1.14);
        assert!(train.camera_back(DVec3::Z * 11.9, DVec3::Z, 1.14) < 0.1);
    }

    #[test]
    fn rail_shoulder_sweeps_continuously_across_posts_and_respects_the_deck() {
        let bart = CarWalk::new(BartCoach, DVec3::ZERO);
        let mut previous = 1.20;
        for i in -45..=45 {
            let z = 0.833 + i as f64 * 0.01;
            let eye = DVec3::new(0., BartCoach.floor() + 1.58, z);
            let room = bart.shoulder_back(eye, DVec3::X, 1.20, &[]);
            assert!(
                (previous - room).abs() < 0.03,
                "jump at z={z}: {previous} -> {room}"
            );
            assert!((room - 0.9272).hypot(z - 0.833) >= 0.139);
            if i == 0 {
                assert!(room < 0.80);
            }
            previous = room;
        }
        let below = DVec3::new(0., CaltrainCoach.floor(), 4.943);
        let upper = CarWalk::new(CaltrainCoach, below.with_y(UPPER));
        let eye = DVec3::new(0., UPPER + 1.58, below.z);
        // Lower vestibule post and passengers are both below this lens.
        let passenger = below.with_x(0.67);
        assert_eq!(upper.shoulder_back(eye, DVec3::X, 1.2, &[passenger]), 1.2);
        assert!(upper.shoulder_back(eye, DVec3::X, 1.2, &[passenger.with_y(UPPER)]) < 0.5);
    }

    #[test]
    fn rail_grip_targets_a_real_right_hand_upright_only_in_reach() {
        for car in FLEET {
            let door = car.doors()[1];
            let x = car.half_width() - 0.673;
            for side in [-1., 1.] {
                let feet = DVec3::new((x - 0.33) * side, car.floor(), door - side * 0.45);
                let walk = CarWalk::new(car, feet);
                let contact = walk.right_grip(-DVec3::Z * side, 1.75).unwrap();
                assert!(
                    (contact.x - x * side).abs() < 1e-6
                        && (contact.z - door + side * 0.833).abs() < 1e-6
                );
                assert!((1.35..1.55).contains(&(contact.y - car.floor())));
                assert!(walk.right_grip(DVec3::Z * side, 1.75).is_none());
                if car.double_deck() {
                    let upper = CarWalk::new(car, feet.with_y(UPPER));
                    assert!(upper.right_grip(-DVec3::Z * side, 1.75).is_none());
                }
            }
        }
        let mut walk = BartCoach.board(1., -7.202);
        stroll(&mut walk, DVec3::NEG_X * 0.814);
        stroll(&mut walk, DVec3::Z * 0.222);
        let rod = walk.right_grip(DVec3::Z, 1.75).unwrap();
        assert!((rod.x - 0.157).abs() < 1e-6 && (rod.z + 6.60).abs() < 1e-6);
        assert!(
            CarWalk::new(BartCoach, DVec3::ZERO)
                .right_grip(DVec3::Z, 1.75)
                .is_none()
        );
    }

    #[test]
    fn rail_aisle_post_allows_a_clear_passage_and_supports_a_standing_rider() {
        for layout in [BartCab, BartCoach] {
            let mut walk = layout.board(1., 0.);
            for _ in 0..48 {
                assert!(!walk.step(1. / 60., -DVec3::X * 1.48, 0., false, &[]));
            }
            for _ in 0..25 {
                assert!(!walk.step(1. / 60., DVec3::Z * 1.48, 0., false, &[]));
            }
            let pole = walk.right_grip(DVec3::Z, 1.75).unwrap();
            assert!(pole.distance(DVec3::new(-0.25, layout.floor() + 1.54, 1.0)) < 1e-6);
            let first_row = layout
                .seats()
                .iter()
                .filter(|s| s.feet.x > 0. && s.facing.z != 0.)
                .map(|s| s.feet.x - 0.225)
                .reduce(f64::min)
                .unwrap();
            assert!(first_row - (pole.x + POST_RADIUS) > 0.76);
            // Both the natural route from the doorway and the centreline continue down the car.
            stroll(&mut walk, DVec3::Z * 2.);
            assert!(walk.feet().z > 2.6);
            let mut centre = CarWalk::new(layout, DVec3::ZERO);
            stroll(&mut centre, DVec3::Z * 2.);
            assert!(centre.feet().z > 1.99);
            let mut blocked = CarWalk::new(layout, DVec3::new(pole.x, layout.floor(), 0.));
            stroll(&mut blocked, DVec3::Z * 2.);
            assert!((0.7..0.78).contains(&blocked.feet().z));
            assert!(
                blocked.shoulder_back(blocked.feet() + DVec3::Y * 1.58, DVec3::Z, 1.2, &[]) < 0.14
            );
        }
    }

    #[test]
    fn rail_every_boarding_well_reaches_aisle_and_only_exits_on_an_open_side() {
        for car in FLEET {
            for &z in car.doors() {
                for side in [-1., 1.] {
                    let platform = DVec3::new(side * (car.half_width() + 0.6), car.floor(), z);
                    assert!(car.can_board(platform, side));
                    assert!(!car.can_board(platform, -side));
                    assert!(!car.can_board(platform, 0.5 * side));
                    assert!(!car.can_board(platform.with_y(UPPER), side));
                    assert!(!car.can_board(platform.with_z(z + 0.75), side));
                    assert!(!car.can_board(platform + side * DVec3::X, side));
                    let mut w = car.board(side, z);
                    assert!(!w.at_threshold());
                    let dx = w.feet().x * DVec3::X;
                    stroll(&mut w, -dx);
                    assert!(w.feet().x.abs() < 1e-6, "{car:?} {z} {:?}", w.feet());
                    assert!(!w.step(1., dx * 2., -side, false, &[]));
                    assert!(w.feet().x.abs() < car.half_width());
                    assert!(w.step(1., dx, side, false, &[]));
                    assert!(w.feet().x * side >= car.half_width());
                }
            }
        }
    }

    #[test]
    fn rail_bart_wheelchair_bays_are_clear_and_the_nearest_priority_pair_faces_forward() {
        for car in [BartCab, BartCoach] {
            let seats = car.seats();
            for p in [
                DVec3::new(1.1052, car.floor(), -1.729),
                DVec3::new(-0.7832, car.floor(), -1.749),
            ] {
                assert!(car.walkable(p, 0.), "blocked wheelchair bay at {p:?}");
            }
            assert!(seats.iter().all(|s| {
                let centre = s.feet.z - 0.11 * s.facing.z;
                s.feet.x > 0. && !(-2.3..-1.2).contains(&centre)
                    || s.feet.x < 0. && (centre + 1.749).abs() > 0.001
            }));
            let row = |z: f64, sign: f64| {
                seats
                    .iter()
                    .filter(|s| s.facing.z == sign && (s.feet.z - 0.11 * sign - z).abs() < 0.001)
                    .count()
            };
            assert_eq!(row(1.749, 1.), 2);
            for z in [2.975, 3.901, 4.827, 5.753] {
                assert_eq!(row(z, -1.), 2);
            }
            assert_eq!(row(-2.675, 1.), 2);
        }
    }

    #[test]
    fn rail_every_seat_on_both_decks_has_a_clear_sit_and_stand_route() {
        for (car, count) in FLEET.into_iter().zip([49, 53, 44, 100, 100]) {
            assert_eq!(car.seats().len(), count, "{car:?}");
            for &seat in car.seats() {
                let approach = seat.feet + seat.facing * 0.285;
                let start = approach.with_x(0.);
                let mut w = CarWalk::new(car, start);
                assert_eq!(w.feet(), start);
                w.look(seat.feet - start);
                assert!(w.can_sit(&[]));
                interact(&mut w, &[]);
                assert_eq!(w.reserved(), Some(seat.feet), "{car:?} target {seat:?}");
                let mut progress = 0.;
                for _ in 0..150 {
                    let before = w.feet();
                    assert!(!w.step(1. / 60., DVec3::Z, 0., false, &[]));
                    assert!(w.feet().distance(before) < 0.05);
                    let pose = w.seat_pose().unwrap();
                    assert!(pose.progress >= progress && !pose.rising);
                    progress = pose.progress;
                }
                assert!(w.is_seated());
                assert!(w.feet().distance(seat.feet) < 1e-6);
                assert!(w.seat_pose().unwrap().facing.dot(seat.facing) > 0.999);
                interact(&mut w, &[start]);
                assert!(w.is_seated(), "blocked exit");
                interact(&mut w, &[]);
                assert!(w.seat_pose().unwrap().rising);
                for _ in 0..150 {
                    let before = w.feet();
                    assert!(!w.step(1. / 60., DVec3::ZERO, 0., false, &[]));
                    assert!(w.feet().distance(before) < 0.05);
                }
                assert_eq!(w.feet(), start);
                assert_eq!(w.reserved(), None);
                interact(&mut w, &[seat.feet]);
                assert_ne!(w.reserved(), Some(seat.feet));
            }
        }
    }

    #[test]
    fn rail_both_kiss_stairs_connect_to_upper_aisle_and_back() {
        for car in [CaltrainCab, CaltrainCoach] {
            for s in [-1., 1.] {
                let mut w = CarWalk::new(car, DVec3::new(0., car.floor(), s * 6.6));
                let along = s * DVec3::Z;
                stroll(&mut w, along);
                assert!(w.feet().z.abs() < FIRST_STEP);
                stroll(&mut w, DVec3::X * 0.4);
                assert!(w.feet().x < 0.16, "walked through a lower post");
                stroll(&mut w, -along * 0.35);
                let side = 0.765 - w.feet().x;
                stroll(&mut w, DVec3::X * side);
                let mut y = car.floor();
                for _ in 0..112 {
                    stroll(&mut w, along * 0.025);
                    assert!((0.0..=0.028).contains(&(w.feet().y - y)));
                    y = w.feet().y;
                    if y > car.floor() && y < UPPER {
                        assert!(w.on_stairs());
                    }
                }
                assert_eq!(y, UPPER);
                // The shorter cab landing has just enough room to turn.
                let offset = w.feet().x;
                stroll(&mut w, -DVec3::X * offset);
                assert!(w.feet().x.abs() < 1e-6, "{car:?} {s} {:?}", w.feet());
                let top = w.feet().z;
                stroll(&mut w, -DVec3::Z * top);
                assert!(w.feet().distance(DVec3::Y * UPPER) < 1e-6);
                stroll(&mut w, DVec3::Z * top);
                stroll(&mut w, DVec3::X * offset);
                stroll(&mut w, -along * 3.);
                assert_eq!(w.feet().y, car.floor());
            }
        }
    }

    #[test]
    fn rail_kiss_gangway_connects_cars_but_stops_at_the_cab() {
        let mut car = CarWalk::new(CaltrainCab, DVec3::new(0.06, UPPER, 0.));
        stroll(&mut car, DVec3::NEG_Z * 14.);
        assert_eq!(car.gangway(), Some(-1.));
        assert!(car.cross_to(BartCoach, 1.).is_none());
        assert!(car.cross_to(CaltrainCab, 1.).is_none());
        let mut coach = car.cross_to(CaltrainCoach, 1.).unwrap();
        assert_eq!(coach.feet().x, car.feet().x);
        assert!((coach.feet().z - 12.555).abs() < 0.04);
        stroll(&mut coach, DVec3::NEG_Z * 26.);
        assert_eq!(coach.gangway(), Some(-1.));
        let mut rear = coach.cross_to(CaltrainCab, -1.).unwrap();
        assert_eq!(rear.feet().x, -coach.feet().x);
        stroll(&mut rear, DVec3::Z * 26.);
        assert!(rear.feet().z > 9.5 && rear.feet().z < 9.7);
        assert!(rear.gangway().is_none());
    }

    #[test]
    fn rail_passengers_leave_a_path_between_doors_and_yield_to_an_exchange() {
        for (layout, standing, exchange, lane, end) in [
            (BartCab, [0.05, 5.94], [0.58, 7.202], -0.48, 7.7),
            (Muni, [-0.425, -3.52], [0.58, -2.256], 0., -8.72),
        ] {
            let floor = layout.floor();
            let people = [standing, exchange].map(|[x, z]| DVec3::new(x, floor, z));
            let mut w = CarWalk::new(layout, DVec3::new(lane, floor, 0.));
            assert!(!w.step(1., DVec3::Z * end, 0., false, &people));
            assert!((w.feet().z - end).abs() < 1e-5, "{layout:?} {:?}", w.feet());
            let mut w = CarWalk::new(layout, DVec3::new(0., floor, exchange[1]));
            for i in 0..45 {
                let p = people[1] - DVec3::X * (0.02 * i as f64);
                let prior = w.feet();
                assert!(!w.step(1. / 60., DVec3::ZERO, 1., false, &[p]));
                assert!(w.feet().distance(p) >= 0.399);
                assert!(w.feet().distance(prior) < 0.031);
            }
        }
    }

    #[test]
    fn rail_sweep_blocks_walls_posts_seats_people_and_closed_doors() {
        let mut w = CarWalk::new(BartCab, DVec3::ZERO);
        stroll(&mut w, DVec3::Z * 20.);
        assert!((6.1..6.3).contains(&w.feet().z));
        let mut w = CarWalk::new(Muni, DVec3::ZERO);
        stroll(&mut w, DVec3::Z * 5.);
        assert!((w.feet().z - 5.).abs() < 1e-6);
        assert!(!w.step(1., DVec3::X * 4., 1., false, &[]));
        assert!((0.35..0.46).contains(&w.feet().x));
        let mut w = CarWalk::new(BartCab, DVec3::ZERO);
        let npc = w.feet() + DVec3::Z * 2.;
        assert!(!w.step(1., DVec3::Z * 6., 0., false, &[npc]));
        assert!((1.55..1.61).contains(&w.feet().z));
        let mut w = BartCoach.board(1., 0.);
        assert!(!w.step(0.1, DVec3::X, 1., false, &[]));
        assert!(w.at_threshold());
        assert!(!w.step(0.4, DVec3::X, 0.4, false, &[]));
        assert!(!w.at_threshold());
    }
}
