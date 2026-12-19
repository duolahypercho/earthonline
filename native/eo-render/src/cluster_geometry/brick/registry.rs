//! Source-qualified visibility identities for props outside the city object
//! buffer. These IDs must never be used to index the city's GpuObjects.

use crate::cluster_geometry::{
    MISSING,
    submission::{Key, Primitive},
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Role {
    pub part: u32,
    /// Source-local material identity, independent of table ordering.
    pub original_material: u32,
    /// Index in the active prop material table.
    pub resolved_material: u32,
    pub rigid: bool,
}

/// Keep one registry for the renderer's lifetime. Revising an asset or
/// removing a role does not release its ID for use by a different key.
#[derive(Debug)]
pub struct Registry {
    next: u32,
    ids: HashMap<Key, u32>,
}

impl Registry {
    /// Pass the renderer's full object count, including reserved city slots.
    pub fn new(first_id: u32) -> Self {
        Self {
            next: first_id,
            ids: HashMap::new(),
        }
    }

    /// Return fresh metadata in the caller's role order. Only the stable key
    /// determines identity. A failed batch consumes no IDs.
    pub fn register(
        &mut self,
        source: &str,
        object: u64,
        revision: [u8; 32],
        roles: &[Role],
        material_count: u32,
    ) -> Option<Vec<Primitive>> {
        if source.trim().is_empty() || roles.is_empty() {
            return None;
        }
        let source: Arc<str> = source.into();
        let mut parts = HashSet::with_capacity(roles.len());
        let mut next = self.next;
        let mut out = Vec::with_capacity(roles.len());
        for &role in roles {
            if role.part == MISSING
                || role.original_material == MISSING
                || role.resolved_material >= material_count
                || !parts.insert(role.part)
            {
                return None;
            }
            let key = Key {
                source: source.clone(),
                object,
                part: role.part,
            };
            let scene_id = if let Some(&id) = self.ids.get(&key) {
                id
            } else {
                let id = next;
                // MISSING is the exhausted cursor, never a published ID.
                next = next.checked_add(1)?;
                id
            };
            out.push(Primitive {
                key,
                revision,
                scene_id,
                original_material: role.original_material,
                resolved_material: role.resolved_material,
                rigid: role.rigid,
            });
        }
        for p in &out {
            if p.scene_id >= self.next {
                self.ids.insert(p.key.clone(), p.scene_id);
            }
        }
        self.next = next;
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn role(part: u32) -> Role {
        Role {
            part,
            original_material: 100 + part,
            resolved_material: part % 3,
            rigid: part < 3,
        }
    }

    #[test]
    fn registration_preserves_keys_across_revision_reorder_and_rebinding() {
        let mut registry = Registry::new(800);
        let mut roles = [0, 1, 2, 3, 4, 5].map(role);
        let original = registry
            .register("source-a", 72, [1; 32], &roles, 3)
            .unwrap();
        roles.reverse();
        roles[0].resolved_material = 0;
        roles[0].rigid = true;
        let revised = registry
            .register("source-a", 72, [2; 32], &roles, 3)
            .unwrap();
        for (i, (p, r)) in revised.iter().zip(roles).enumerate() {
            assert_eq!(p.key, original[5 - i].key);
            assert_eq!(p.scene_id, 800 + r.part);
            assert_eq!(p.revision, [2; 32]);
            assert_eq!(p.original_material, r.original_material);
            assert_eq!(p.resolved_material, r.resolved_material);
            assert_eq!(p.rigid, r.rigid);
        }
        for (source, object, expected) in [("source-b", 72, 806), ("source-a", 73, 807)] {
            let p = registry
                .register(source, object, [1; 32], &roles[..1], 3)
                .unwrap();
            assert_eq!(p[0].scene_id, expected);
        }
    }

    #[test]
    fn invalid_late_role_leaves_the_entire_batch_unregistered() {
        let mut registry = Registry::new(25);
        assert!(registry.register(" ", 0, [0; 32], &[role(0)], 3).is_none());
        assert!(registry.register("a", 0, [0; 32], &[], 3).is_none());
        for bad in [
            role(0),
            Role {
                part: MISSING,
                ..role(1)
            },
            Role {
                original_material: MISSING,
                ..role(1)
            },
            Role {
                resolved_material: 3,
                ..role(1)
            },
        ] {
            assert!(
                registry
                    .register("a", 0, [0; 32], &[role(0), bad], 3)
                    .is_none()
            );
        }
        let p = registry
            .register("a", 0, [0; 32], &[role(1), role(0)], 3)
            .unwrap();
        assert_eq!((p[0].scene_id, p[1].scene_id), (25, 26));
    }

    #[test]
    fn exhaustion_rejects_new_keys_and_retains_registered_ids() {
        let mut registry = Registry::new(MISSING - 1);
        let mut register = |roles: &[Role]| registry.register("a", 1, [9; 32], roles, 3);
        assert!(register(&[role(0), role(1)]).is_none());
        assert_eq!(register(&[role(1)]).unwrap()[0].scene_id, MISSING - 1);
        assert!(register(&[role(0)]).is_none());
        assert_eq!(register(&[role(1)]).unwrap()[0].scene_id, MISSING - 1);
    }
}
