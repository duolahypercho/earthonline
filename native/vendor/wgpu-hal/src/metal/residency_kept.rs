//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): which residency set belongs to a
//! list of ray structures (`set_keep_residency_set`). The logic alone, so it can be tested
//! without a device.

use alloc::{sync::Arc, vec::Vec};

/// A set that this many lookups in a row did not ask for is let go.
pub const KEEP: u32 = 8;

#[derive(Debug)]
struct Entry<V> {
    list: Vec<usize>,
    value: Arc<V>,
    idle: u32,
}

/// The lookups between two looks at what has stayed.
pub const SETTLE: u32 = 64;
/// How many members must have come to stay before the steady set is made again for them.
pub const WORTH: usize = 8;

/// A list in two parts: a steady one, chosen rarely from what every list of the last
/// `SETTLE` lookups held, and the rest. Every member of a list is in one of the two, so
/// making both resident is making the list resident.
#[derive(Debug, Default)]
pub struct Steady {
    /// Sorted. The steady set holds exactly these, until `split` says it changed.
    base: Vec<usize>,
    /// Sorted: what every list since the last look held.
    stayed: Vec<usize>,
    lookups: u32,
}

/// What `split` answers.
#[derive(Debug, PartialEq, Eq)]
pub struct Parts {
    /// `Steady::base` is new: make its set again, from the objects of this list.
    pub base_changed: bool,
    /// Sorted: the members of the list that the steady set does not hold.
    pub rest: Vec<usize>,
}

impl Steady {
    pub fn base(&self) -> &[usize] {
        &self.base
    }

    pub fn split(&mut self, list: impl Iterator<Item = usize>) -> Parts {
        let mut list: Vec<usize> = list.collect();
        list.sort_unstable();
        list.dedup();
        if self.lookups == 0 {
            self.stayed.clone_from(&list);
        } else {
            self.stayed.retain(|m| list.binary_search(m).is_ok());
        }
        self.lookups += 1;
        let mut base_changed = false;
        if self.lookups >= SETTLE {
            let gone = self.base.iter().any(|m| self.stayed.binary_search(m).is_err());
            let come = self.stayed.len() > self.base.len() + WORTH;
            // Everything that stayed is in this list, so the set can be made from it.
            if gone || come {
                self.base.clone_from(&self.stayed);
                base_changed = true;
            }
            self.lookups = 0;
        }
        list.retain(|m| self.base.binary_search(m).is_err());
        Parts {
            base_changed,
            rest: list,
        }
    }
}

/// Sets by the list they were made from. Several, because the passes of one frame may use
/// different lists.
#[derive(Debug)]
pub struct KeptSets<V> {
    entries: Vec<Entry<V>>,
}

impl<V> Default for KeptSets<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<V> KeptSets<V> {
    /// The value made for exactly these identities, or a new one from `make`. Order and
    /// repeats do not count: a submit that also builds the top level structure names each
    /// member twice. `make`'s value must keep the listed objects alive, so that no identity
    /// is given to another object while its entry is here.
    pub fn get(
        &mut self,
        list: impl Iterator<Item = usize>,
        make: impl FnOnce() -> V,
    ) -> Arc<V> {
        let mut list: Vec<usize> = list.collect();
        list.sort_unstable();
        list.dedup();
        let found = self.entries.iter().position(|e| e.list == list);
        for (i, entry) in self.entries.iter_mut().enumerate() {
            entry.idle = if Some(i) == found { 0 } else { entry.idle + 1 };
        }
        let value = match found {
            Some(i) => Arc::clone(&self.entries[i].value),
            None => {
                let value = Arc::new(make());
                self.entries.push(Entry {
                    list,
                    value: Arc::clone(&value),
                    idle: 0,
                });
                value
            }
        };
        self.entries.retain(|e| e.idle < KEEP);
        value
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
