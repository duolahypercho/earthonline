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
