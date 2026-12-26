//! A thing a person carries or leads is drawn only with its person: a held
//! prop (a bag, a cup, a phone, an umbrella) with nobody by it, a leash whose
//! girth or segment is not a leash's, and a body with a broken pose value are
//! not drawn. Instances are kept in place (other records index them) and drawn
//! with no size.

use crate::GpuAgent;

/// What an instance is, for this rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Piece {
    Person,
    /// Held by a person.
    Held,
    /// A leash's segment (`CREATURE_STRETCH`: steer its length, scale its girth).
    Leash,
    Other,
}

/// A held thing lies within this of its person's feet on the ground, metres
/// (a pushed cart the furthest), and this far above or below them.
const REACH_M: f32 = 1.8;
const REACH_UP_M: f32 = 2.6;
const REACH_DOWN_M: f32 = 0.4;
/// A lead's webbing is 6 mm half thick and a segment 1.8 m / 8.
const LEASH_GIRTH_MOST_M: f32 = 0.02;
const LEASH_SEGMENT_MOST_M: f32 = 0.6;

fn finite(a: &GpuAgent) -> bool {
    a.pos.iter().chain(&a.rot).all(|v| v.is_finite()) && a.scale.is_finite() && a.steer.is_finite()
}

/// Hide every stray among `out`; returns how many.
pub fn hide_strays(piece: impl Fn(u32) -> Piece, out: &mut [GpuAgent]) -> usize {
    let people: Vec<[f32; 3]> = out.iter().filter(|a| piece(a.model) == Piece::Person && finite(a) && a.scale > 0.0).map(|a| a.pos).collect();
    let held_by_someone = |p: [f32; 3]| {
        people.iter().any(|q| {
            let dy = p[1] - q[1];
            (p[0] - q[0]).hypot(p[2] - q[2]) <= REACH_M && dy <= REACH_UP_M && dy >= -REACH_DOWN_M
        })
    };
    let mut hidden = 0;
    for a in out {
        let stray = !finite(a)
            || match piece(a.model) {
                Piece::Held => !held_by_someone(a.pos),
                Piece::Leash => a.scale > LEASH_GIRTH_MOST_M || a.steer > LEASH_SEGMENT_MOST_M,
                Piece::Person | Piece::Other => false,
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

    fn at(model: u32, x: f32, y: f32, scale: f32, steer: f32) -> GpuAgent {
        GpuAgent { pos: [x, y, 0.0], model, rot: [0.0, 0.0, 0.0, 1.0], scale, steer, ..Default::default() }
    }

    /// A bag without its person, a fat or long leash and a broken body are
    /// not drawn; the bag in a hand and the thin leash are.
    #[test]
    fn attached_pieces_are_drawn_only_with_their_person() {
        let piece = |m: u32| [Piece::Person, Piece::Held, Piece::Leash, Piece::Other][m as usize];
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
        ];
        assert_eq!(hide_strays(piece, &mut out), 5);
        let drawn: Vec<bool> = out.iter().map(|a| a.scale > 0.0).collect();
        assert_eq!(drawn, [true, true, false, false, true, false, false, false, true]);
    }
}
