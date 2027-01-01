//! Explicitly placed primitive snapshots. A pose is the actual baked
//! vertex slice already registered in the scene, never a bind-pose hint.
use super::{Primitive, Vertex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ordinary,
    Rigid,
    Posed(u64),
}

#[derive(Clone, Copy, Debug)]
pub struct Registration<'a> {
    pub primitive: &'a Primitive,
    pub state: State,
}

pub struct BakedPose<'a> {
    pub owner: &'a Primitive,
    pub serial: u64,
    pub first_vertex: u32,
    pub vertices: &'a [Vertex],
}

impl BakedPose<'_> {
    pub(super) fn matches(&self, absolute: u32, vertex: &Vertex) -> bool {
        absolute
            .checked_sub(self.first_vertex)
            .and_then(|i| self.vertices.get(i as usize))
            .is_some_and(|v| bytemuck::bytes_of(v) == bytemuck::bytes_of(vertex))
    }
}

pub struct Frame<'a> {
    pub serial: u64,
    pub poses: &'a [BakedPose<'a>],
}
