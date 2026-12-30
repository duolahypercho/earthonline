//! A thing a person carries or leads is drawn only with its person: a held
//! prop (a bag, a cup, a phone, an umbrella) with nobody by it, a leash whose
//! girth or segment is not a leash's or with no person and dog at its ends,
//! and a body with a broken pose value are not drawn. Instances are kept in place (other records index them) and drawn
//! with no size.

use crate::GpuAgent;
use crate::library::Library;

/// What an instance is, for this rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Piece {
    Person,
    /// Held by a person.
    Held,
    /// A leash's segment (`CREATURE_STRETCH`: steer its length, scale its girth).
    Leash,
    Dog,
    Other,
}

/// A held thing lies within this of its person's feet on the ground, metres
/// (an arm's length; a pushed cart stands 0.44 m ahead), and this far above or
/// below them. It is its nearest person's: with them left out it goes too,
/// whoever else stands by.
const REACH_M: f32 = 1.0;
const REACH_UP_M: f32 = 2.6;
const REACH_DOWN_M: f32 = 0.4;
/// A lead's webbing is 6 mm half thick and a segment 1.8 m / 8.
const LEASH_GIRTH_MOST_M: f32 = 0.02;
const LEASH_SEGMENT_MOST_M: f32 = 0.6;
/// A segment of a lead starts within this of its person's and its dog's feet
/// on the ground (the lead is 1.8 m).
const LEASH_END_M: f32 = 2.6;

/// What `model` of the library is.
pub fn piece_of(lib: &Library, model: u32) -> Piece {
    let meta = &lib.meta;
    if meta.leash_model == Some(model) {
        Piece::Leash
    } else if meta.phone_model == Some(model) || meta.handheld_prop_models.contains(&model) {
        Piece::Held
    } else if lib.creature(crate::creatures::BULLDOG.name).is_some_and(|d| d.model == model) {
        Piece::Dog
    } else if lib.models.get(model as usize).is_some_and(|m| m.class == crate::CLASS_PERSON) {
        Piece::Person
    } else {
        Piece::Other
    }
}

fn finite(a: &GpuAgent) -> bool {
    a.pos.iter().chain(&a.rot).all(|v| v.is_finite()) && a.scale.is_finite() && a.steer.is_finite()
}

/// A person's body about the lens: this far out on the ground, metres (the reach of a head
/// bent over a phone or of an elbow, and the near plane: at the capsule's radius alone the
/// picture went through an open neck).
const LENS_RADIUS_M: f32 = 0.85;
/// A film camera shows no one standing still nearer than this ahead of it.
const CLOSE_UP_M: f32 = 4.0;
/// Half the cone "ahead" spans (cosine of 50 degrees).
const AHEAD_COS: f32 = 0.643;
/// Slower than this a person stands.
const STANDING_MPS: f32 = 0.1;
/// Walkers give a camera this much room, metres, centre to centre.
pub const CAMERA_ROOM_M: f64 = 0.8;

/// (`--platform-riders`) No one is left this close about where the eye starts,
/// metres on the ground.
pub const START_CLEAR_M: f32 = 1.5;
/// An eye that moves this far between two frames has been cut to a new start.
const START_CUT_M: f32 = 30.0;

/// Who stood or walked about the eye where it started, on any path (walkers,
/// riders, beach people): left out until the eye is cut elsewhere, so no one
/// vanishes or comes back as it moves. A person is known by body and outfit;
/// one without an outfit of their own is left to `clear_camera`.
#[derive(Debug, Default)]
pub struct EyeStart {
    last: Option<glam::Vec3>,
    hidden: std::collections::HashSet<(u32, u32)>,
}

impl EyeStart {
    /// Returns how many of `out` it left out.
    pub fn clear(&mut self, piece: impl Fn(u32) -> Piece, eye: glam::Vec3, out: &mut [GpuAgent]) -> usize {
        let person = |a: &GpuAgent| piece(a.model) == Piece::Person && a.flags & crate::AGENT_PLAYER == 0;
        let who = |a: &GpuAgent| (a.color & 0x00ff_ffff != 0x00ff_ffff).then_some((a.model, a.color & 0x00ff_ffff));
        if self.last.is_none_or(|last| last.distance(eye) > START_CUT_M) {
            // the first frame that has anybody at all decides the start
            if !out.iter().any(person) {
                return 0;
            }
            self.hidden = out.iter().filter(|a| person(a) && (a.pos[0] - eye.x).hypot(a.pos[2] - eye.z) < START_CLEAR_M && (a.pos[1] - eye.y).abs() < 3.0).filter_map(who).collect();
        }
        self.last = Some(eye);
        let mut n = 0;
        for a in out {
            if a.scale > 0.0 && person(a) && who(a).is_some_and(|w| self.hidden.contains(&w)) {
                a.scale = 0.0;
                n += 1;
            }
        }
        n
    }
}

#[cfg(test)]
#[test]
fn the_eye_starts_with_room_about_it() {
    let at = |x: f32, color: u32| GpuAgent { pos: [x, 0.0, 0.0], scale: 1.0, color, ..Default::default() };
    let eye = glam::Vec3::new(0.0, 1.7, 0.0);
    let mut start = EyeStart::default();
    let mut out = [at(1.0, 1), at(2.0, 2)];
    assert_eq!(start.clear(|_| Piece::Person, eye, &mut out), 1);
    assert_eq!((out[0].scale, out[1].scale), (0.0, 1.0));
    // the near one stays out after walking off, the far one stays drawn close by
    let mut out = [at(9.0, 1), at(0.5, 2)];
    assert_eq!(start.clear(|_| Piece::Person, eye + glam::Vec3::X, &mut out), 1);
    assert_eq!((out[0].scale, out[1].scale), (0.0, 1.0));
    let mut out = [at(100.0, 1)];
    assert_eq!(start.clear(|_| Piece::Person, eye + glam::Vec3::X * 50.0, &mut out), 0);
}

/// No person in the lens: anyone whose body holds or touches the camera at
/// `eye` is not drawn (all of them: one mesh; what they carry and lead goes
/// with them, `hide_strays`). With `film` (no one is playing: a still, a film
/// or a free camera) neither is anyone standing within `CLOSE_UP_M` ahead. The
/// player's own body (`AGENT_PLAYER`) is left alone. Returns how many.
pub fn clear_camera(piece: impl Fn(u32) -> Piece, eye: glam::Vec3, forward: glam::Vec3, film: bool, out: &mut [GpuAgent]) -> usize {
    let ahead = glam::Vec2::new(forward.x, forward.z).normalize_or_zero();
    let mut hidden = 0;
    for a in out {
        if piece(a.model) != Piece::Person || a.flags & crate::AGENT_PLAYER != 0 || a.scale <= 0.0 {
            continue;
        }
        let to = glam::Vec2::new(a.pos[0] - eye.x, a.pos[2] - eye.z);
        let flat = to.length();
        let up = eye.y - a.pos[1];
        let inside = flat < LENS_RADIUS_M && (-0.3..=2.1 * a.scale.max(0.6)).contains(&up);
        let close_up = film && flat < CLOSE_UP_M && a.speed < STANDING_MPS && to.dot(ahead) > flat * AHEAD_COS && up.abs() < 3.0;
        if inside || close_up {
            a.scale = 0.0;
            hidden += 1;
        }
    }
    hidden
}

/// Who a moving shot leaves out, decided once for each person against the whole
/// camera path, so no one blinks out as the camera gets there or comes back
/// behind it: anyone the path's lens would hold, and anyone standing who would
/// be within `CLOSE_UP_M` ahead of it. A person is known by body and outfit.
#[derive(Debug, Default)]
pub struct ShotCrowd {
    path: Vec<(glam::Vec3, glam::Vec3)>,
    chosen: std::collections::HashMap<(u32, u32), bool>,
}

impl ShotCrowd {
    /// `path` is (eye, forward) for every frame of the shot.
    pub fn new(path: Vec<(glam::Vec3, glam::Vec3)>) -> Self {
        Self { path, chosen: Default::default() }
    }

    /// The path's eyes at least `spacing` metres apart, at most 256.
    pub fn path_eyes(&self, spacing: f32) -> Vec<glam::Vec3> {
        let mut eyes: Vec<glam::Vec3> = Vec::new();
        for &(eye, _) in &self.path {
            if eyes.len() < 256 && eyes.last().is_none_or(|last| last.distance(eye) >= spacing) {
                eyes.push(eye);
            }
        }
        eyes
    }

    /// `clear_camera` over the whole path, film view. Returns how many.
    pub fn clear(&mut self, piece: impl Fn(u32) -> Piece, out: &mut [GpuAgent]) -> usize {
        let mut hidden = 0;
        for a in out {
            if piece(a.model) != Piece::Person || a.flags & crate::AGENT_PLAYER != 0 || a.scale <= 0.0 {
                continue;
            }
            let hide = *self.chosen.entry((a.model, a.color)).or_insert_with(|| {
                self.path.iter().any(|&(eye, forward)| clear_camera(|_| Piece::Person, eye, forward, true, &mut [*a]) > 0)
            });
            if hide {
                a.scale = 0.0;
                hidden += 1;
            }
        }
        hidden
    }
}

/// Hide every stray among `out`; returns how many.
pub fn hide_strays(piece: impl Fn(u32) -> Piece, out: &mut [GpuAgent]) -> usize {
    let places = |what| -> Vec<[f32; 3]> { out.iter().filter(|a| piece(a.model) == what && finite(a) && a.scale > 0.0).map(|a| a.pos).collect() };
    let people = places(Piece::Person);
    let dogs = places(Piece::Dog);
    let by = |list: &[[f32; 3]], p: [f32; 3]| list.iter().any(|q| (p[0] - q[0]).hypot(p[2] - q[2]) <= LEASH_END_M && (p[1] - q[1]).abs() <= LEASH_END_M);
    // everybody, the ones given no size too: a hidden holder still owns it
    let bodies: Vec<([f32; 3], bool)> = out.iter().filter(|a| piece(a.model) == Piece::Person && finite(a)).map(|a| (a.pos, a.scale > 0.0)).collect();
    let held_by_someone = |p: [f32; 3]| {
        bodies
            .iter()
            .map(|&(q, drawn)| (q, drawn, (p[0] - q[0]).hypot(p[2] - q[2])))
            .filter(|&(q, _, flat)| flat <= REACH_M && p[1] - q[1] <= REACH_UP_M && p[1] - q[1] >= -REACH_DOWN_M)
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .is_some_and(|(_, drawn, _)| drawn)
    };
    let mut hidden = 0;
    for a in out {
        let stray = !finite(a)
            || match piece(a.model) {
                Piece::Held => !held_by_someone(a.pos),
                Piece::Leash => a.scale > LEASH_GIRTH_MOST_M || a.steer > LEASH_SEGMENT_MOST_M || !by(&people, a.pos) || !by(&dogs, a.pos),
                Piece::Person | Piece::Dog | Piece::Other => false,
            };
        if stray && a.scale != 0.0 {
            (a.scale, a.steer) = (0.0, 0.0);
            if !a.pos.iter().all(|v| v.is_finite()) {
                a.pos = [0.0, -1.0e4, 0.0];
            }
            hidden += 1;
        }
    }
    hidden
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cup whose holder the lens rule left out goes with them, though another
    /// person stands near enough to have held it; nobody near, no cup.
    #[test]
    fn a_left_out_holder_takes_the_cup_along() {
        let at = |model: u32, x: f32, y: f32, scale: f32| GpuAgent { model, pos: [x, y, 0.0], scale, rot: [0.0, 0.0, 0.0, 1.0], ..Default::default() };
        let piece = |m| if m == 1 { Piece::Person } else { Piece::Held };
        let mut out = [at(1, 0.0, 0.0, 0.0), at(2, 0.3, 1.4, 1.0), at(1, 1.0, 0.0, 1.0)];
        hide_strays(piece, &mut out);
        assert_eq!(out[1].scale, 0.0);
        let mut out = [at(1, 0.0, 0.0, 1.0), at(2, 0.3, 1.4, 1.0)];
        assert_eq!(hide_strays(piece, &mut out), 0);
        let mut out = [at(1, 1.5, 0.0, 1.0), at(2, 0.0, 1.4, 1.0)];
        assert_eq!(hide_strays(piece, &mut out), 1);
    }

    trait Moved {
        fn moved(self, z: f32) -> Self;
    }
    impl Moved for GpuAgent {
        fn moved(mut self, z: f32) -> Self {
            self.pos[2] = z;
            self
        }
    }

    #[test]
    fn a_clip_leaves_out_the_same_people_from_first_frame_to_last() {
        // the camera walks 20 m along +x at head height; one stands on the path's
        // far end, one well off it, one walks and starts clear of the path.
        let path: Vec<_> = (0..=200).map(|i| (glam::Vec3::new(i as f32 * 0.1, 1.6, 0.0), glam::Vec3::X)).collect();
        let person = |color: u32, x: f32, z: f32, speed: f32| GpuAgent { pos: [x, 0.0, z], color, speed, scale: 1.0, ..Default::default() };
        let mut shot = ShotCrowd::new(path);
        let mut sets = Vec::new();
        for frame in 0..10 {
            let mut out = [person(1, 18.0, 0.0, 0.0), person(2, 5.0, 8.0, 0.0), person(3, 30.0, 6.0 - frame as f32 * 0.7, 1.4)];
            shot.clear(|_| Piece::Person, &mut out);
            sets.push(out.iter().filter(|a| a.scale == 0.0).map(|a| a.color).collect::<Vec<_>>());
        }
        let eyes = shot.path_eyes(0.8);
        assert!(eyes.len() >= 24 && eyes.windows(2).all(|w| w[0].distance(w[1]) >= 0.8), "{}", eyes.len());
        assert_eq!(sets[0], vec![1]);
        assert!(sets.iter().all(|s| *s == sets[0]), "{sets:?}");
    }

    fn at(model: u32, x: f32, y: f32, scale: f32, steer: f32) -> GpuAgent {
        GpuAgent { pos: [x, y, 0.0], model, rot: [0.0, 0.0, 0.0, 1.0], scale, steer, ..Default::default() }
    }

    /// A bag without its person, a fat or long leash and a broken body are
    /// not drawn; the bag in a hand and the thin leash are.
    #[test]
    fn attached_pieces_are_drawn_only_with_their_person() {
        let piece = |m: u32| [Piece::Person, Piece::Held, Piece::Leash, Piece::Other, Piece::Dog][m as usize];
        let mut out = vec![
            at(0, 0.0, 0.0, 1.0, 0.0),
            at(1, 0.4, 0.9, 1.0, 0.0),   // in the person's hand
            at(1, 9.0, 0.9, 1.0, 0.0),   // nobody by it
            at(1, 0.4, 3.5, 1.0, 0.0),   // over their head
            at(2, 0.2, 0.8, 0.006, 0.22), // a lead
            at(2, 0.2, 0.8, 0.95, 0.22),  // a lead as thick as an arm
            at(2, 0.2, 0.8, 0.006, 4.0),  // a lead across the street
            at(0, f32::NAN, 0.0, 1.0, 0.0),
            at(3, 50.0, 0.0, 1.0, 0.0),
            at(4, 0.8, 0.0, 1.0, 0.0),
        ];
        assert_eq!(hide_strays(piece, &mut out), 5);
        let drawn: Vec<bool> = out.iter().map(|a| a.scale > 0.0).collect();
        assert_eq!(drawn, [true, true, false, false, true, false, false, false, true, true]);
    }

    /// A walker (and so its hand) moved 2 km in one step while its dog has
    /// not been placed again: the lead built between them is not drawn, nor a
    /// lead whose person or dog is gone; with both there it is.
    #[test]
    fn a_lead_across_a_jump_is_not_drawn() {
        let piece = |m: u32| [Piece::Person, Piece::Held, Piece::Leash, Piece::Other, Piece::Dog][m as usize];
        let lead = |hand: glam::Vec3, collar: glam::Vec3, with_person: bool, with_dog: bool| {
            let points = crate::feed::leash_points(hand, collar, crate::feed::LEASH_M, 0.0);
            let mut out = vec![];
            if with_person {
                out.push(at(0, hand.x + 0.2, 0.0, 1.0, 0.0));
            }
            if with_dog {
                out.push(at(4, collar.x, 0.0, 1.0, 0.0));
            }
            let first = out.len();
            crate::feed::leash_instances(2, &points, crate::feed::LEASH_RADIUS_M, 0, &mut out);
            hide_strays(piece, &mut out);
            (out.len() - first, out[first..].iter().filter(|a| a.scale > 0.0).count())
        };
        let (collar, near) = (glam::Vec3::new(0.7, 0.3, 0.0), glam::Vec3::new(0.0, 0.9, 0.0));
        assert_eq!(lead(near, collar, true, true), (8, 8));
        let (built, drawn) = lead(near + glam::Vec3::X * 2000.0, collar, true, true);
        assert!(built == 8 && drawn == 0, "{drawn} of {built} segments across 2 km");
        assert_eq!(lead(near, collar, false, true).1, 0, "no person");
        assert_eq!(lead(near, collar, true, false).1, 0, "no dog");
    }

    /// A walker in the camera and a rider standing in front of a film camera
    /// are not drawn; the player, a walker passing 3 m ahead, someone behind
    /// and someone a storey below are.
    #[test]
    fn nobody_is_drawn_in_the_lens() {
        let piece = |m: u32| [Piece::Person, Piece::Held, Piece::Leash, Piece::Other, Piece::Dog][m as usize];
        let person = |x: f32, z: f32, y: f32, speed: f32| GpuAgent { speed, ..at(0, x, y, 1.0, 0.0).moved(z) };
        let eye = glam::Vec3::new(0.0, 1.6, 0.0);
        let fwd = glam::Vec3::new(0.0, 0.0, -1.0);
        let mut out = vec![
            person(0.55, -0.55, 0.0, 1.3), // around the lens, their head bent toward it
            person(0.3, -2.5, 0.0, 0.0), // standing ahead
            person(0.3, -3.0, 0.0, 1.3), // walking past ahead
            person(0.0, 2.0, 0.0, 0.0),  // behind
            person(0.0, -2.0, -6.0, 0.0), // a storey below
            person(0.1, -0.1, 0.0, 0.0),
        ];
        out[5].flags = crate::AGENT_PLAYER;
        let mut play = out.clone();
        assert_eq!(clear_camera(piece, eye, fwd, true, &mut out), 2);
        assert_eq!(out.iter().map(|a| a.scale > 0.0).collect::<Vec<_>>(), [false, false, true, true, true, true]);
        assert_eq!(clear_camera(piece, eye, fwd, false, &mut play), 1, "in play only the body about the lens");
    }
}
