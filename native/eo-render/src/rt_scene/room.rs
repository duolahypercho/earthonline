//! Where a traced model's vertices and indices go in the dynamic pool, and `--whole-traced-props`
//! (off; read at launch, the pool is made at start).
//!
//! Off: one after another in the pool, a model that does not fit is left out (as it was).
//! On: parts whose index lists are equal word for word share one copy (a person's five poses),
//! and a second stretch at the buffer's end takes what the pool cannot: up to 1.75 M vertex words
//! and 5.0 M index words in all. The shaders read both the same way: a part's `v_rel` and `i_rel`
//! count from the pool's bases and reach past them, as the skin slots' do.
use super::{DYN_IDX_BASE_W, DYN_IDX_CAP, DYN_VERT_BASE_W, DYN_VERT_CAP};
use std::collections::HashMap;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--whole-traced-props", "--no-whole-traced-props"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The second stretch's room: vertices and index words past the pool's own caps.
pub(super) const MORE_VERTS: u32 = 1_750_000 - DYN_VERT_CAP as u32;
pub(super) const MORE_IDX: u32 = 5_000_000 - DYN_IDX_CAP as u32;

/// The second stretch, as `v_rel` and `i_rel` see its first vertex and index word.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stretch {
    pub v_rel: u32,
    pub i_rel: u32,
}

impl Stretch {
    /// Laid at `end_w` (words) or just past it, and the buffer's end with it.
    pub fn after(end_w: u64) -> (Self, u64) {
        // a vertex's address must be a whole number of 5-word vertices from the buffer's start
        let verts = end_w.next_multiple_of(5);
        let idx = verts + u64::from(MORE_VERTS) * 5;
        let at = Self { v_rel: ((verts - DYN_VERT_BASE_W as u64) / 5) as u32, i_rel: (idx - DYN_IDX_BASE_W as u64) as u32 };
        (at, idx + u64::from(MORE_IDX))
    }
}

/// A model's place: its vertices, and for each part its index words and whether to write them.
#[derive(Debug)]
pub(super) struct Placed {
    pub v_rel: u32,
    pub parts: Vec<(u32, bool)>,
}

#[derive(Default)]
pub(super) struct Room {
    /// Index lists already in the buffer (`None`: every part is written, off).
    shared: Option<HashMap<Vec<u32>, u32>>,
    stretch: Option<Stretch>,
    pub more_verts: u32,
    pub more_idx: u32,
}

impl Room {
    pub fn new(whole: bool, stretch: Option<Stretch>) -> Self {
        Self { shared: whole.then(HashMap::new), stretch: stretch.filter(|_| whole), ..Self::default() }
    }

    /// The caps in force: vertices, index words.
    pub fn caps(&self) -> (usize, usize) {
        match self.stretch {
            Some(_) => (DYN_VERT_CAP + MORE_VERTS as usize, DYN_IDX_CAP + MORE_IDX as usize),
            None => (DYN_VERT_CAP, DYN_IDX_CAP),
        }
    }

    /// Room for `nv` vertices and the parts' index lists, or `None` and nothing taken. The pool
    /// first, then the second stretch.
    pub fn place(&mut self, vert_next: &mut u32, idx_next: &mut u32, nv: u32, parts: &[&[u32]]) -> Option<Placed> {
        // the words to write: every part's, or each new list's once
        let new: u32 = match &self.shared {
            None => parts.iter().map(|p| p.len() as u32).sum(),
            Some(seen) => parts.iter().enumerate()
                .filter(|(i, p)| !seen.contains_key(**p) && !parts[..*i].contains(p))
                .map(|(_, p)| p.len() as u32)
                .sum(),
        };
        let verts_in_pool = (*vert_next + nv) as usize <= DYN_VERT_CAP;
        let idx_in_pool = (*idx_next + new) as usize <= DYN_IDX_CAP;
        if !verts_in_pool && !self.stretch.is_some() || !verts_in_pool && self.more_verts + nv > MORE_VERTS {
            return None;
        }
        if !idx_in_pool && !self.stretch.is_some() || !idx_in_pool && self.more_idx + new > MORE_IDX {
            return None;
        }
        let v_rel = if verts_in_pool {
            *vert_next += nv;
            *vert_next - nv
        } else {
            self.more_verts += nv;
            self.stretch.map(|s| s.v_rel + self.more_verts - nv)?
        };
        let base = if idx_in_pool { *idx_next } else { self.stretch.map(|s| s.i_rel + self.more_idx)? };
        let mut at = base;
        let parts = parts.iter().map(|p| {
            if let Some(&i_rel) = self.shared.as_ref().and_then(|seen| seen.get(*p)) {
                return (i_rel, false);
            }
            let i_rel = at;
            at += p.len() as u32;
            if let Some(seen) = &mut self.shared {
                seen.insert(p.to_vec(), i_rel);
            }
            (i_rel, true)
        }).collect();
        if idx_in_pool {
            *idx_next = at;
        } else {
            self.more_idx += at - base;
        }
        Some(Placed { v_rel, parts })
    }

    /// Room for vertices alone, `most` of them or what is left, and at least `least`: the pool
    /// first, then the second stretch, as `place`. Its first vertex and its size, or `None` and
    /// nothing taken. (a dented car's copy, dented.rs)
    pub fn vertices(&mut self, vert_next: &mut u32, least: u32, most: u32) -> Option<(u32, u32)> {
        let most = most.max(least);
        let left = (DYN_VERT_CAP as u32).saturating_sub(*vert_next);
        if least <= left {
            let n = most.min(left);
            *vert_next += n;
            return Some((*vert_next - n, n));
        }
        let stretch = self.stretch?;
        let left = MORE_VERTS.saturating_sub(self.more_verts);
        (least <= left).then(|| {
            let n = most.min(left);
            self.more_verts += n;
            (stretch.v_rel + self.more_verts - n, n)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer as `register_dyn_library` writes it, read back as a shader reads a part.
    fn run(room: &mut Room, models: &[(u32, Vec<Vec<u32>>)]) -> (Vec<Option<Placed>>, u32, u32) {
        let (mut v, mut i) = (0, 0);
        let mut words = HashMap::new();
        let placed: Vec<_> = models.iter().map(|(nv, parts)| {
            let lists: Vec<&[u32]> = parts.iter().map(Vec::as_slice).collect();
            let p = room.place(&mut v, &mut i, *nv, &lists)?;
            for (list, &(i_rel, write)) in lists.iter().zip(&p.parts) {
                if write {
                    for (k, w) in list.iter().enumerate() {
                        assert!(words.insert(i_rel as usize + k, *w).is_none(), "a word written twice");
                    }
                }
            }
            Some(p)
        }).collect();
        for ((_, parts), p) in models.iter().zip(&placed) {
            for (list, &(i_rel, _)) in parts.iter().zip(p.iter().flat_map(|p| &p.parts)) {
                let read: Vec<u32> = (0..list.len()).map(|k| words[&(i_rel as usize + k)]).collect();
                assert_eq!(&read, list, "a part's triangles changed");
            }
        }
        (placed, v, i)
    }

    fn list(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|k| seed * 1000 + k % 97).collect()
    }

    #[test]
    fn whole_traced_props_is_off_until_named() {
        assert!(!requested(["eo-app"].into_iter()));
        assert!(requested(["--whole-traced-props"].into_iter()));
        assert!(!requested(["--whole-traced-props", "--no-whole-traced-props"].into_iter()));
    }

    #[test]
    fn off_lays_every_part_one_after_another() {
        let pose = vec![list(1, 300), list(2, 30)];
        let (placed, v, i) = run(&mut Room::new(false, None), &[(10, pose.clone()), (10, pose)]);
        assert_eq!((v, i), (20, 660));
        let second = placed[1].as_ref().unwrap();
        assert_eq!((second.v_rel, &second.parts), (10, &vec![(330, true), (630, true)]));
    }

    #[test]
    fn equal_index_lists_share_one_copy_and_every_part_reads_its_own_triangles() {
        let pose = vec![list(1, 300), list(2, 30), list(1, 300)];
        let models = [(10, pose.clone()), (10, pose), (10, vec![list(2, 30), list(3, 6)])];
        let (placed, v, i) = run(&mut Room::new(true, None), &models);
        assert_eq!((v, i), (30, 336));
        assert!(placed[1].as_ref().unwrap().parts.iter().all(|p| !p.1));
    }

    #[test]
    fn a_full_pool_sends_the_rest_to_the_second_stretch() {
        let (at, end) = Stretch::after(20_000_001);
        assert_eq!((DYN_VERT_BASE_W + at.v_rel as usize * 5) % 5, 0);
        assert!(DYN_VERT_BASE_W + at.v_rel as usize * 5 >= 20_000_001);
        assert_eq!(end, (DYN_IDX_BASE_W + at.i_rel as usize) as u64 + u64::from(MORE_IDX));
        let big = (10, vec![list(1, DYN_IDX_CAP - 3)]);
        let late = (20, vec![list(2, 300)]);
        // without the stretch the late model is left out, and nothing is taken for it
        let (placed, v, i) = run(&mut Room::new(false, None), &[big.clone(), late.clone()]);
        assert!(placed[1].is_none());
        assert_eq!((v, i), (10, DYN_IDX_CAP as u32 - 3));
        let mut room = Room::new(true, Some(at));
        let (placed, _, i) = run(&mut room, &[big, late, (DYN_VERT_CAP as u32, vec![list(3, 3)])]);
        assert_eq!(placed[1].as_ref().unwrap().parts, vec![(at.i_rel, true)]);
        assert_eq!((i, room.more_idx), (DYN_IDX_CAP as u32 - 3, 300));
        // vertices past both caps: left out
        assert!(placed[2].is_none());
    }

    #[test]
    fn vertices_alone_go_where_a_model_would() {
        let (at, _) = Stretch::after(20_000_001);
        let cap = DYN_VERT_CAP as u32;
        for stretch in [None, Some(at)] {
            // the pool as long as it holds the least asked for, and then what is left of it
            let (mut room, mut next) = (Room::new(true, stretch), cap - 25_000);
            assert_eq!(room.vertices(&mut next, 9000, 20_000), Some((cap - 25_000, 20_000)));
            assert_eq!(room.vertices(&mut next, 5000, 20_000), Some((cap - 5000, 5000)));
            assert_eq!((next, room.more_verts), (cap, 0));
        }
        // full: nothing without the second stretch, whatever the switch asked for
        for whole in [false, true] {
            let (mut room, mut next) = (Room::new(whole, None), cap - 10);
            assert_eq!(room.vertices(&mut next, 11, 20_000), None);
            assert_eq!((next, room.more_verts), (cap - 10, 0));
        }
        // with it: beside the models there, neither over the other, and never past its end
        let (mut room, mut next, mut idx) = (Room::new(true, Some(at)), cap - 10, 0);
        let model = room.place(&mut next, &mut idx, 100, &[&list(1, 3)]).unwrap();
        assert_eq!(model.v_rel, at.v_rel);
        assert_eq!(room.vertices(&mut next, 9000, 20_000), Some((at.v_rel + 100, 20_000)));
        assert_eq!(room.place(&mut next, &mut idx, 50, &[&list(1, 3)]).unwrap().v_rel, at.v_rel + 20_100);
        let left = MORE_VERTS - 20_150;
        assert_eq!(room.vertices(&mut next, left + 1, left + 1), None);
        assert_eq!(room.vertices(&mut next, 9000, u32::MAX), Some((at.v_rel + 20_150, left)));
        // (the pool's own last 10 are too few for 11)
        assert_eq!(room.vertices(&mut next, 11, 11), None);
        assert_eq!((next, room.more_verts), (cap - 10, MORE_VERTS));
    }
}
