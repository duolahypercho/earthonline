//! (`--car-lights`) The driver's lamp switch and stalk for the player's cars: headlamp
//! mode (automatic, off, side lamps, low beam, high beam), indicators and hazards with
//! the flasher's click. One state a car, by the car's index; the drawn car and the light
//! gather read it as flag bits ([`drive`]), by lamp role, never by car.
//!
//! Without `--car-lights` [`drive`] returns 0 and the lamps work as before (the dusk
//! and weather switch on the sky's side).

use std::sync::{Mutex, OnceLock};

pub const SWITCHES: [&str; 2] = ["--car-lights", "--no-car-lights"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked(std::env::args()))
}

/// The last of the two flags, else whether the DRIVE umbrella is on the line.
fn asked(args: impl Iterator<Item = String>) -> bool {
    let (mut own, mut umbrella) = (None, false);
    for a in args {
        umbrella |= a == "--drive-next";
        if accepts(&a) {
            own = Some(a == SWITCHES[0]);
        }
    }
    own.unwrap_or(umbrella)
}

/// The `GpuAgent::flags` bits (eo-render `lamp_beams`, agents_car_lights.wgsl read the same).
pub const TURN_LEFT: u32 = 1 << 2;
pub const TURN_RIGHT: u32 = 1 << 3;
pub const REVERSE: u32 = 1 << 4;
pub const BLINK_ON: u32 = 1 << 17;
/// The car's lamps are worked by its driver: the bits below say what is on.
pub const DRIVEN: u32 = 1 << 20;
pub const LOW: u32 = 1 << 21;
pub const HIGH: u32 = 1 << 22;
pub const SIDE: u32 = 1 << 23;
/// Bits 24 to 27: a broken lamp, front left, front right, rear left, rear right.
pub const BROKEN_SHIFT: u32 = 24;
/// The switch stands at automatic with somebody at the wheel: the night decides.
pub const AUTO: u32 = 1 << 28;
/// A dent this deep (m) at an end corner breaks the lamp there.
const BREAK_DEPTH_M: f64 = 0.03;
/// A dent this far along the body (m from its middle) and across (m from the centre line)
/// is at a corner where the lamps sit.
const LAMP_END_M: f64 = 1.6;
const LAMP_SIDE_M: f64 = 0.3;

/// The broken lamps' four bits (front left, front right, rear left, rear right) of a car
/// whose dents are at `dents`: each the hit's centre in the body's frame (+x left, +z
/// nose) and its depth.
pub fn broken_lamps(dents: impl IntoIterator<Item = ([f64; 3], f64)>) -> u32 {
    dents.into_iter().fold(0, |bits, ([x, _, z], depth)| {
        if depth < BREAK_DEPTH_M || z.abs() < LAMP_END_M || x.abs() < LAMP_SIDE_M {
            return bits;
        }
        bits | 1 << (2 * u32::from(z < 0.0) + u32::from(x < 0.0))
    })
}

/// A flasher's rate, hertz: FMVSS 108 S9.3 allows 1 to 2 (60 to 120 a minute).
pub const FLASH_HZ: f64 = 1.4;
/// The stalk cancels once the wheel has been over this way (rad) and is back under [`CANCEL_BACK`].
const CANCEL_TURNED: f64 = 0.20;
const CANCEL_BACK: f64 = 0.04;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Head {
    /// As the dusk and the weather ask; dark when nobody sits in the car.
    #[default]
    Auto,
    Off,
    Side,
    Low,
    High,
}

impl Head {
    /// The switch's next position.
    pub fn next(self) -> Self {
        match self {
            Head::Auto => Head::Off,
            Head::Off => Head::Side,
            Head::Side => Head::Low,
            Head::Low => Head::High,
            Head::High => Head::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Turn {
    #[default]
    None,
    Left,
    Right,
}

/// What the flasher did: the relay's click, for the sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tick {
    pub car: usize,
    pub lamp_on: bool,
}

/// One car's switch and stalk. Time is the caller's, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarLights {
    pub head: Head,
    pub turn: Turn,
    pub hazards: bool,
    /// When the flasher started, so the first flash is at once.
    since: f64,
    /// The broken lamps' four bits ([`broken_lamps`]).
    pub broken: u32,
    lit: bool,
    turned: bool,
}

impl CarLights {
    pub fn flashing(&self) -> bool {
        self.hazards || self.turn != Turn::None
    }

    pub fn toggle_turn(&mut self, side: Turn, now: f64) {
        self.turn = if self.turn == side { Turn::None } else { side };
        self.since = now;
        self.turned = false;
    }

    pub fn toggle_hazards(&mut self, now: f64) {
        self.hazards = !self.hazards;
        self.since = now;
    }

    /// The flasher's lamp at `now`: on for the first half of each period.
    pub fn lamp_on(&self, now: f64) -> bool {
        self.flashing() && ((now - self.since).max(0.0) * FLASH_HZ).fract() < 0.5
    }

    /// The stalk springs back after a turn (`steer`: road wheel angle, positive left).
    pub fn self_cancel(&mut self, steer: f64) {
        let toward = match self.turn {
            Turn::Left => steer,
            Turn::Right => -steer,
            Turn::None => return,
        };
        if toward > CANCEL_TURNED {
            self.turned = true;
        } else if self.turned && toward < CANCEL_BACK {
            self.turn = Turn::None;
            self.turned = false;
        }
    }

    /// The flag bits of a car at `now`. `occupied`: somebody sits at the wheel; in an empty car only
    /// the hazards work.
    pub fn flags(&self, now: f64, occupied: bool, reversing: bool) -> u32 {
        let mut f = match self.head {
            _ if !occupied => DRIVEN,
            Head::Auto => DRIVEN | AUTO,
            Head::Off => DRIVEN,
            Head::Side => DRIVEN | SIDE,
            Head::Low => DRIVEN | SIDE | LOW,
            Head::High => DRIVEN | SIDE | HIGH,
        };
        let (left, right) = (self.hazards || occupied && self.turn == Turn::Left, self.hazards || occupied && self.turn == Turn::Right);
        if left {
            f |= TURN_LEFT;
        }
        if right {
            f |= TURN_RIGHT;
        }
        if self.lamp_on(now) {
            f |= BLINK_ON;
        }
        if reversing && occupied {
            f |= REVERSE;
        }
        f |= self.broken << BROKEN_SHIFT;
        f
    }
}

#[derive(Default)]
struct State {
    cars: Vec<CarLights>,
    ticks: Vec<Tick>,
    now: f64,
}

fn state() -> std::sync::MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn car_at(s: &mut State, car: usize) -> &mut CarLights {
    if s.cars.len() <= car {
        s.cars.resize(car + 1, CarLights::default());
    }
    &mut s.cars[car]
}

/// The flasher's lamp of `car` as last drawn (the sound's tick).
pub fn lit(car: usize) -> bool {
    car_at(&mut state(), car).lit
}

/// What the switch and stalk of `car` stand at (the HUD, the dash).
pub fn of(car: usize) -> CarLights {
    *car_at(&mut state(), car)
}

/// A key of the driver's, by its winit name: `KeyL` the headlamp switch, `Comma` and
/// `Period` the indicators, `Slash` the hazards. False: not a lamp key.
pub fn key(car: usize, code: &str) -> bool {
    if !on() {
        return false;
    }
    let mut s = state();
    let now = s.now;
    let c = car_at(&mut s, car);
    match code {
        "KeyL" => c.head = c.head.next(),
        "Comma" => c.toggle_turn(Turn::Left, now),
        "Period" => c.toggle_turn(Turn::Right, now),
        "Slash" => c.toggle_hazards(now),
        _ => return false,
    }
    true
}

/// What the live setting `car/lamps` moves when it goes from `last` to `now`: a value that
/// was cleared puts its part back (head to automatic, stalk to none), so no car keeps the
/// last position tried.
pub fn cleared(last: (Option<u8>, Option<u8>), now: (Option<u8>, Option<u8>)) -> (Option<u8>, Option<u8>) {
    (now.0.or(last.0.map(|_| 0)), now.1.or(last.1.map(|_| 0)))
}

/// Set the switch and the stalk from numbers (the live setting `car/lamps`, so a test tool
/// that cannot press keys can drive them): `head` 0 automatic, 1 off, 2 side, 3 low,
/// 4 high; `turn` 0 none, 1 left, 2 right, 3 hazards. Only a changed value moves it.
pub fn set(car: usize, head: Option<u8>, turn: Option<u8>) {
    let mut s = state();
    let now = s.now;
    let c = car_at(&mut s, car);
    if let Some(h) = head {
        c.head = [Head::Auto, Head::Off, Head::Side, Head::Low, Head::High][usize::from(h.min(4))];
    }
    if let Some(t) = turn {
        c.hazards = t == 3;
        c.turn = match t {
            1 => Turn::Left,
            2 => Turn::Right,
            _ => Turn::None,
        };
        c.since = now;
        c.turned = false;
    }
}

/// The car's damage as it stands now (its crash record's dents, or none once repaired).
pub fn damage(car: usize, record: Option<&crate::damage::DamageRecord>) {
    let dents = record.into_iter().flat_map(|r| r.dents.iter()).filter(|d| d.energy_j > 0.0).map(|d| ([d.point.x, d.point.y, d.point.z], d.depth_m));
    let broken = broken_lamps(dents);
    car_at(&mut state(), car).broken = broken;
}

/// Once a drawn frame for each of the player's cars: the flag bits to put on the drawn
/// car (0 without `--car-lights`), the stalk's self cancel and the flasher's clicks.
pub fn drive(car: usize, now: f64, occupied: bool, reversing: bool, steer: f64) -> u32 {
    if !on() {
        return 0;
    }
    let mut s = state();
    s.now = now;
    let c = car_at(&mut s, car);
    if occupied {
        c.self_cancel(steer);
    }
    let lit = c.lamp_on(now);
    let changed = lit != c.lit;
    c.lit = lit;
    let flags = c.flags(now, occupied, reversing);
    if changed && occupied && s.ticks.len() < 8 {
        s.ticks.push(Tick { car, lamp_on: lit });
    }
    flags
}

/// The flasher's clicks since the last call (the sound plays one for each).
pub fn take_ticks() -> Vec<Tick> {
    std::mem::take(&mut state().ticks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_lights_switch_runs_round_and_says_what_is_on() {
        let mut c = CarLights::default();
        assert_eq!(c.flags(0.0, true, false), DRIVEN | AUTO, "auto with a driver: the night decides");
        assert_eq!(c.flags(0.0, false, false), DRIVEN, "auto, nobody in it: dark");
        for head in [Head::Side, Head::Low, Head::High] {
            let left = CarLights { head, turn: Turn::Left, ..Default::default() };
            assert_eq!(left.flags(0.0, false, false) & !BLINK_ON, DRIVEN, "{head:?} on, nobody in it: dark");
        }
        let mut seen = vec![];
        for _ in 0..5 {
            c.head = c.head.next();
            seen.push(c.flags(0.0, true, false) & (DRIVEN | SIDE | LOW | HIGH | AUTO));
        }
        assert_eq!(seen, [DRIVEN, DRIVEN | SIDE, DRIVEN | SIDE | LOW, DRIVEN | SIDE | HIGH, DRIVEN | AUTO]);
    }

    #[test]
    fn car_lights_a_dent_at_a_corner_breaks_that_lamp_alone() {
        assert_eq!(broken_lamps([([0.6, 0.7, 2.2], 0.1)]), 1, "front left");
        assert_eq!(broken_lamps([([-0.6, 0.7, -2.2], 0.1)]), 8, "rear right");
        assert_eq!(broken_lamps([([0.0, 0.5, 2.4], 0.2), ([0.9, 0.6, 0.2], 0.2), ([0.6, 0.7, 2.2], 0.01)]), 0, "nose middle, door, scratch");
    }

    #[test]
    fn car_lights_a_cleared_setting_goes_back_to_automatic() {
        let step = |last, now| {
            let (head, turn) = cleared(last, now);
            set(63, head, turn);
            of(63)
        };
        assert_eq!(step((None, None), (Some(1), Some(3))).head, Head::Off);
        assert!(of(63).hazards);
        let c = step((Some(1), Some(3)), (None, None));
        assert_eq!((c.head, c.hazards, c.turn), (Head::Auto, false, Turn::None));
        assert_eq!(cleared((None, None), (None, None)), (None, None), "nothing set: the keys'");
    }

    #[test]
    fn car_lights_indicator_flashes_at_once_and_cancels_after_the_turn() {
        let mut c = CarLights::default();
        c.toggle_turn(Turn::Left, 10.0);
        let at = |c: &CarLights, t: f64| c.flags(t, true, false) & (TURN_LEFT | TURN_RIGHT | BLINK_ON);
        assert_eq!(at(&c, 10.0), TURN_LEFT | BLINK_ON);
        assert_eq!(at(&c, 10.0 + 0.6 / FLASH_HZ), TURN_LEFT);
        assert_eq!(at(&c, 10.0 + 1.1 / FLASH_HZ), TURN_LEFT | BLINK_ON);
        c.self_cancel(-0.3);
        assert_eq!(c.turn, Turn::Left, "the other way does not cancel");
        c.self_cancel(0.3);
        c.self_cancel(0.02);
        assert_eq!(c.turn, Turn::None);
        c.toggle_hazards(0.0);
        assert_eq!(at(&c, 0.0), TURN_LEFT | TURN_RIGHT | BLINK_ON);
    }
}
