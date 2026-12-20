//! Active VT split experiment. Each group of eight frame IDs selects one
//! early opaque list. Replay its original commands to test material selection
//! and per-page demand, including requests from overdraw.
//! The first group is a null trial. The last tries all lists simultaneously.
#[cfg(test)]
#[path = "split_tests.rs"]
mod tests;
pub(crate) use crate::virtual_texture::split::{PARTIAL, lane};

pub(super) fn abba(id: u64) -> u8 {
    [0, PARTIAL, PARTIAL, 0][(id / 24 % 4) as usize]
}

const MASKS: [u8; 9] = [0, 1, 2, 4, 8, 16, 32, 64, 127];

pub(super) fn mask(id: u64) -> u8 {
    MASKS[(id / 8 % MASKS.len() as u64) as usize]
}
