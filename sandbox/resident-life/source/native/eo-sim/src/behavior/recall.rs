//! Restore observed episodes without replaying the event, changing a
//! relationship, or counting a second encounter.
use super::*;

impl MemoryEntry {
    /// A snapshot can identify the player and other registered residents.
    /// Weather and hearsay lack a bound counterpart or original witness.
    pub(crate) fn bound_actor(&self, owner: u32, cohort: &[u32]) -> bool {
        match self.kind {
            MemoryKind::FriendlyGreeting
            | MemoryKind::WaveFromPlayer
            | MemoryKind::BumpedByPlayer
            | MemoryKind::AggressiveHonk
            | MemoryKind::CarStolenByPlayer
            | MemoryKind::WitnessedCrime
            | MemoryKind::WitnessedBump
            | MemoryKind::TailedByPlayer => self.actor_id == PLAYER_ACTOR_ID,
            MemoryKind::FriendlyChat
            | MemoryKind::HostileArgument
            | MemoryKind::WitnessedArgument => {
                self.actor_id != owner
                    && self.actor_id != PLAYER_ACTOR_ID
                    && self.actor_id != ID_NONE
                    && cohort.contains(&self.actor_id)
            }
            MemoryKind::RainCaught | MemoryKind::GossipWarning | MemoryKind::GossipPraise => false,
        }
    }

    pub(crate) fn valid_recall(&self, now: f64) -> bool {
        now.is_finite()
            && self.time.is_finite()
            && self.time <= now
            && (0. ..=1.).contains(&self.salience)
            && (0. ..=1.).contains(&self.confidence)
            && (-1. ..=1.).contains(&self.valence)
            && self.decayed_salience(now) >= 0.02
    }
}

impl MemoryRing {
    /// Reuse the native capacity and refresh rules. A serialized duplicate
    /// that would silently collapse into another entry is invalid.
    pub(crate) fn from_recall(entries: &[MemoryEntry]) -> Option<Self> {
        if entries.len() > MEMORY_SLOTS {
            return None;
        }
        let mut ring = Self::default();
        for &entry in entries {
            ring.push(entry);
        }
        (ring.len() == entries.len()).then_some(ring)
    }
}

impl BehaviorEngine {
    pub(crate) fn restore_recall(&mut self, cid: u32, ring: MemoryRing) {
        if !ring.is_empty() || self.minds.contains_key(&cid) {
            self.mind_mut(cid).memories = ring;
        }
    }

    pub(crate) fn restore_drives(&mut self, cid: u32, drives: CitizenDrives) {
        self.mind_mut(cid).drives = drives;
    }
}
