//! Bind a compiled property policy to an already measured native contact.
//! A tag cannot create a contact, a load, a grip, or an exception to the
//! native ownership, reservation, reach and force checks.
use super::{Contact, Interactions, Point, Use};
use crate::property::{Action, Actor, Address, Registry, Scope, Witness};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub(super) struct Bindings {
    entries: BTreeMap<u64, Binding>,
}

/// A retired key stays blocked. Re-advertising the same numeric ID alone
/// must not revive either an old grant or the legacy unrestricted path.
#[derive(Clone, Debug, Default)]
struct Binding {
    identity: Option<Identity>,
    grants: Option<Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Identity {
    scope: Scope,
    roster: Vec<Actor>,
    address: Address,
    witness: Witness,
    contact: Physical,
    grip_m: Option<[f32; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Physical {
    venue: u32,
    slot: Option<u32>,
    action: Use,
    owner: Option<u32>,
    radius_m: f32,
    reach_m: f32,
    load: Option<(f64, f64)>,
    // The actual grip is allowed to move with a held item or a door leaf.
    fixed: Option<(Point, Point)>,
}

impl Physical {
    fn of(contact: &Contact) -> Self {
        Self {
            venue: contact.venue,
            slot: contact.slot,
            action: contact.action,
            owner: contact.owner,
            radius_m: contact.radius_m,
            reach_m: contact.reach_m,
            load: contact.load.map(|load| (load.mass_kg, load.grip_n)),
            fixed: (!matches!(contact.action, Use::Open | Use::Carry))
                .then_some((contact.point, contact.normal)),
        }
    }
}

impl Bindings {
    pub(super) fn retire(&mut self, id: u64) -> bool {
        self.entries
            .get_mut(&id)
            .is_some_and(|entry| entry.grants.take().is_some())
    }

    /// Called after venue or owner teardown. Check only explicitly bound
    /// keys, including replacements that no longer have the same geometry.
    pub(super) fn retain_live(&mut self, objects: &BTreeMap<u64, Contact>) {
        for (&id, entry) in &mut self.entries {
            if entry.grants.is_some()
                && !objects.get(&id).is_some_and(|contact| {
                    entry
                        .identity
                        .as_ref()
                        .is_some_and(|pin| pin.contact == Physical::of(contact))
                })
            {
                entry.grants = None;
            }
        }
    }
}

fn policy(action: Use) -> Action {
    match action {
        Use::Open => Action::Open,
        Use::Sit => Action::Sit,
        Use::Rest => Action::Sleep,
        Use::SetDown => Action::Place,
        Use::Pay => Action::Pay,
        Use::Carry => Action::Grab,
        // Collect is the counter pad. Taking the item requires an independent
        // Carry claim and cannot inherit permission from its support.
        Use::Collect | Use::Read | Use::Handle | Use::Stand => Action::Use,
    }
}

impl Interactions {
    /// Install policy for a known object or part. An untargeted, unbound
    /// legacy contact stays on its original path.
    pub fn bind_property(&mut self, registry: &Registry, id: u64, at: &Address) -> Result<()> {
        self.install_property(registry, id, at, None)
    }

    /// The caller supplies the loaded object's independently measured
    /// local grip. A world-space contact point does not establish it.
    pub fn bind_grab_property(
        &mut self,
        registry: &Registry,
        id: u64,
        at: &Address,
        grip_m: [f32; 3],
    ) -> Result<()> {
        self.install_property(registry, id, at, Some(grip_m))
    }

    fn install_property(
        &mut self,
        registry: &Registry,
        id: u64,
        at: &Address,
        grip_m: Option<[f32; 3]>,
    ) -> Result<()> {
        // A stale attempt may not leave an earlier version's authority
        // usable. Successful replacement requires an explicit revocation.
        let was_live = self.unbind_property(id);
        ensure!(
            registry.controls(at),
            "property is outside the controlled inventory"
        );
        // A failed installation on a controlled key must never leave it
        // available to unguarded callers, even on the first attempt.
        self.block_property_contact(id);
        ensure!(!was_live, "unbind the previous property before rebinding");
        let entry = self.property.entries.get_mut(&id).unwrap();
        let node = registry.node(at).context("unknown property address")?;
        let contact = self
            .objects
            .get(&id)
            .context("missing live property contact")?;
        let action = policy(contact.action);
        ensure!(
            node.possible.contains(&action),
            "contact has no corresponding inventory action"
        );
        if contact.action == Use::Carry {
            let pickup = registry
                .tag(at)
                .and_then(|tag| tag.pickup.as_ref())
                .context("portable item requires an authored pickup")?;
            let load = contact
                .load
                .context("portable item requires a measured native load")?;
            ensure!(
                at.object.is_some()
                    && at.part.is_none()
                    && contact.slot.is_none()
                    && pickup.hands == 1
                    && grip_m == Some(pickup.grip_m)
                    && load.mass_kg.is_finite()
                    && load.mass_kg > 0.
                    && load.grip_n.is_finite()
                    && load.can_lift()
                    && load.mass_kg as f32 == pickup.mass_kg,
                "unsupported or mismatched pickup geometry, hand count, mass or grip capacity"
            );
        } else {
            ensure!(
                grip_m.is_none(),
                "a fixture cannot be bound as a portable item"
            );
        }
        let identity = Identity {
            scope: registry.scope().clone(),
            roster: registry.actors().collect(),
            address: at.clone(),
            witness: node.witness(),
            contact: Physical::of(contact),
            grip_m,
        };
        ensure!(
            entry.identity.as_ref().is_none_or(|old| old == &identity),
            "stale property contact or changed identity"
        );
        let grants: Vec<_> = identity
            .roster
            .iter()
            .copied()
            .filter(|&actor| registry.allows(actor, at, action))
            .map(|actor| actor.resident)
            .collect();
        entry.identity = Some(identity);
        entry.grants = Some(grants);
        Ok(())
    }

    /// Revoke authority without changing physical custody or promoting
    /// waiters. An explicit, authenticated rebind is needed to use it again.
    pub fn unbind_property(&mut self, id: u64) -> bool {
        let retired = self.property.retire(id);
        if retired {
            self.revoke_property_door(id);
        }
        retired
    }

    /// Fence a discovered controlled contact before its geometry is known.
    /// Even a failed or incomplete measurement cannot restore legacy access.
    pub fn block_property_contact(&mut self, id: u64) {
        self.property.entries.entry(id).or_default().grants = None;
        self.revoke_property_door(id);
    }

    /// Use the authenticated venue rather than a potentially recycled live
    /// contact's venue. Unrelated rooms retain their own policies and holds.
    pub fn unbind_venue_properties(&mut self, venue: u32) {
        for entry in self.property.entries.values_mut() {
            if entry
                .identity
                .as_ref()
                .is_some_and(|pin| pin.contact.venue == venue)
            {
                entry.grants = None;
            }
        }
        let door = super::fixture(venue, super::DOOR);
        if self.property.entries.contains_key(&door) {
            self.revoke_property_door(door);
        }
    }

    pub fn unbind_all_properties(&mut self) {
        for entry in self.property.entries.values_mut() {
            entry.grants = None;
        }
        for (&venue, state) in &mut self.doorways {
            if self
                .property
                .entries
                .contains_key(&super::fixture(venue, super::DOOR))
            {
                state.revoke();
            }
        }
    }

    /// Policy gate only. True means the caller must still perform the
    /// ordinary native action, claim and physical checks.
    pub fn property_allowed(&self, cid: u32, id: u64, action: Use) -> bool {
        self.property_allows(cid, id, action)
    }

    /// Callers that have the live resident record can additionally check
    /// its household against the enrolled actor, without consulting tags.
    pub fn property_allowed_actor(&self, actor: Actor, id: u64, action: Use) -> bool {
        self.property_allows(actor.resident, id, action)
            && self.property.entries.get(&id).is_none_or(|entry| {
                entry
                    .identity
                    .as_ref()
                    .is_some_and(|pin| pin.roster.binary_search(&actor).is_ok())
            })
    }

    pub(super) fn property_allows(&self, cid: u32, id: u64, action: Use) -> bool {
        let Some(entry) = self.property.entries.get(&id) else {
            return true;
        };
        let Some(grants) = &entry.grants else {
            return false;
        };
        if grants.binary_search(&cid).is_err() {
            return false;
        }
        self.get(id).is_some_and(|contact| {
            contact.id == id
                && contact.action == action
                && contact.accepts(cid)
                && entry
                    .identity
                    .as_ref()
                    .is_some_and(|pin| pin.contact == Physical::of(contact))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interaction::{Claim, Load};
    use crate::property::{Access, Document, Node, Pickup, Principal, SCHEMA, Tag};

    const OWNER: u32 = 8;
    const GUEST: u32 = 9;
    const ROOM: u32 = 13;
    const CUP: u64 = 101;
    const CHAIR: u64 = 102;
    const PAD: u64 = 103;
    const POINT: Point = [2., 1., 4.];
    const GRIP: [f32; 3] = [0., 0.03, 0.];

    fn address(object: &str) -> Address {
        Address {
            building: "cafe".into(),
            level: Some(0),
            room: Some("main".into()),
            object: Some(object.into()),
            part: None,
        }
    }

    fn registry(
        room_access: Access,
        chair_access: Access,
        pickup: Option<Pickup>,
        seed: u32,
    ) -> Registry {
        registry_for(room_access, chair_access, pickup, seed, 1)
    }

    fn registry_for(
        room_access: Access,
        chair_access: Access,
        pickup: Option<Pickup>,
        seed: u32,
        household: u32,
    ) -> Registry {
        let scope = Scope {
            map: "harbor".into(),
            world: 0,
            seed,
        };
        let roster = [
            Actor {
                resident: OWNER,
                household,
            },
            Actor {
                resident: GUEST,
                household: 2,
            },
        ];
        let node = |at: Address, kind: &str, possible: Vec<Action>| Node {
            at,
            name: kind.into(),
            kind: kind.into(),
            asset: None,
            plan: Some("cafe-01".into()),
            possible,
        };
        let room = address("chair").parent().unwrap();
        let level = room.parent().unwrap();
        let nodes = vec![
            node(level.parent().unwrap(), "building", vec![Action::Enter]),
            node(level, "floor", vec![Action::Enter]),
            node(room, "room", vec![Action::Enter]),
            node(address("chair"), "furniture", vec![Action::Sit]),
            node(address("cup"), "cup", vec![Action::Use, Action::Grab]),
            node(address("pad"), "counter", vec![Action::Use, Action::Place]),
        ];
        let mut room = Tag::new(&nodes[2]);
        room.access = room_access;
        room.owner = Some(Principal::Resident(GUEST));
        let mut chair = Tag::new(&nodes[3]);
        chair.access = chair_access;
        chair.owner = Some(Principal::Resident(OWNER));
        let mut cup = Tag::new(&nodes[4]);
        cup.access = Access::Public;
        cup.owner = Some(Principal::Resident(OWNER));
        cup.actions = Some(if pickup.is_some() {
            vec![Action::Grab]
        } else {
            vec![Action::Use]
        });
        cup.pickup = pickup;
        let mut pad = Tag::new(&nodes[5]);
        pad.access = Access::Public;
        let doc = Document {
            version: SCHEMA,
            scope: scope.clone(),
            tags: vec![room, chair, cup, pad],
        };
        Registry::compile(doc, &scope, nodes, &roster).unwrap()
    }

    fn pickup() -> Pickup {
        Pickup {
            mass_kg: Load::drink(false).mass_kg as f32,
            hands: 1,
            grip_m: GRIP,
        }
    }

    fn contact(id: u64, action: Use) -> Contact {
        Contact::new(id, ROOM, action, POINT, [0., 1., 0.], 0.024, 0.83)
    }

    fn cup() -> Contact {
        let mut c = contact(CUP, Use::Carry);
        c.owner = Some(OWNER);
        c.load = Some(Load::drink(false));
        c
    }

    #[test]
    fn public_cafe_does_not_grant_a_private_chair_or_make_it_portable() {
        let private = registry(Access::Public, Access::Private, Some(pickup()), 1);
        let public = registry(Access::Public, Access::Public, Some(pickup()), 1);
        let mut book = Interactions::default();
        assert!(book.advertise(contact(CHAIR, Use::Sit)));
        book.bind_property(&private, CHAIR, &address("chair"))
            .unwrap();
        assert_eq!(book.request(GUEST, CHAIR, Use::Sit), Claim::Unavailable);
        assert_eq!(book.get(CHAIR).unwrap().reserved, None);
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Ready);
        assert_eq!(book.request(GUEST, CHAIR, Use::Sit), Claim::Unavailable);
        assert!(book.get(CHAIR).unwrap().waiting.is_empty());
        book.release(OWNER, CHAIR);
        assert!(book.unbind_property(CHAIR));
        book.bind_property(&public, CHAIR, &address("chair"))
            .unwrap();
        assert_eq!(book.request(GUEST, CHAIR, Use::Carry), Claim::Unavailable);
        assert_eq!(book.request(GUEST, CHAIR, Use::Sit), Claim::Ready);
        assert_eq!(book.engage(GUEST, CHAIR, POINT), Claim::Ready);
        assert_eq!(book.request(100, CHAIR, Use::Sit), Claim::Unavailable);
    }

    #[test]
    fn owned_cup_still_needs_room_access_and_explicit_grab() {
        for (access, pickup) in [
            (Access::Locked, Some(pickup())),
            (Access::Private, Some(pickup())),
            (Access::Public, None),
        ] {
            let policy = registry(access, Access::Public, pickup, 1);
            let mut book = Interactions::default();
            assert!(book.advertise(cup()));
            let bound = book.bind_grab_property(&policy, CUP, &address("cup"), GRIP);
            assert_eq!(bound.is_ok(), pickup.is_some());
            assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Unavailable);
            assert_eq!(book.get(CUP).unwrap().reserved, None);
            assert_eq!(book.engage(OWNER, CUP, POINT), Claim::Unavailable);
        }
        let policy = registry(Access::Public, Access::Public, None, 1);
        let mut book = Interactions::default();
        assert!(book.advertise(cup()));
        assert!(book.advertise(contact(PAD, Use::Collect)));
        book.bind_property(&policy, PAD, &address("pad")).unwrap();
        assert_eq!(book.request(OWNER, PAD, Use::Collect), Claim::Ready);
        assert_eq!(book.engage(OWNER, PAD, POINT), Claim::Ready);
        assert!(
            book.bind_grab_property(&policy, CUP, &address("cup"), GRIP)
                .is_err()
        );
        assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Unavailable);
    }

    #[test]
    fn verified_pickup_keeps_native_owner_reach_capacity_and_support() {
        let policy = registry(Access::Public, Access::Public, Some(pickup()), 1);
        let mut book = Interactions::default();
        assert!(book.advertise(cup()));
        assert!(book.advertise(contact(PAD, Use::SetDown)));
        book.bind_grab_property(&policy, CUP, &address("cup"), GRIP)
            .unwrap();
        book.bind_property(&policy, PAD, &address("pad")).unwrap();
        assert_eq!(book.request(GUEST, CUP, Use::Carry), Claim::Unavailable);
        assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Ready);
        assert_eq!(book.engage(OWNER, CUP, [0.; 3]), Claim::OutOfReach);
        assert_eq!(book.engage(OWNER, CUP, POINT), Claim::Ready);
        assert!(book.place(OWNER, CUP, PAD, POINT));
        book.objects
            .get_mut(&CUP)
            .unwrap()
            .load
            .as_mut()
            .unwrap()
            .grip_n = 0.;
        assert!(!book.retrieve(OWNER, CUP, POINT));
        assert_eq!(book.on_surface(CUP), Some(PAD));
        assert_eq!(book.get(PAD).unwrap().occupant, Some(OWNER));
        book.objects.get_mut(&CUP).unwrap().load = Some(Load::drink(false));
        assert!(book.retrieve(OWNER, CUP, POINT));
        assert_eq!(book.get(CUP).unwrap().occupant, Some(OWNER));
        assert_eq!(book.get(PAD).unwrap().occupant, None);
    }

    #[test]
    fn declared_owner_and_native_owner_are_independent_requirements() {
        let policy = registry(Access::Public, Access::Public, Some(pickup()), 1);
        let mut book = Interactions::default();
        let mut item = cup();
        item.owner = Some(GUEST);
        assert!(book.advertise(item));
        book.bind_grab_property(&policy, CUP, &address("cup"), GRIP)
            .unwrap();
        assert!(!book.property_allowed(GUEST, CUP, Use::Carry));
        assert!(!book.property_allowed(OWNER, CUP, Use::Carry));
        assert_eq!(book.request(GUEST, CUP, Use::Carry), Claim::Unavailable);
        assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Unavailable);
        assert_eq!(book.get(CUP).unwrap().reserved, None);
    }

    #[test]
    fn author_cannot_supply_missing_grip_mass_or_a_second_hand() {
        let policy = registry(Access::Public, Access::Public, Some(pickup()), 1);
        let mut book = Interactions::default();
        let mut unloaded = cup();
        unloaded.load = None;
        assert!(book.advertise(unloaded));
        assert!(
            book.bind_grab_property(&policy, CUP, &address("cup"), GRIP)
                .is_err()
        );
        assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Unavailable);
        book.objects.insert(CUP, cup());
        assert!(book.bind_property(&policy, CUP, &address("cup")).is_err());
        assert!(
            book.bind_grab_property(&policy, CUP, &address("cup"), [0.; 3])
                .is_err()
        );
        for wrong in [
            Pickup {
                hands: 2,
                ..pickup()
            },
            Pickup {
                mass_kg: 0.1,
                ..pickup()
            },
        ] {
            let mismatch = registry(Access::Public, Access::Public, Some(wrong), 1);
            assert!(
                book.bind_grab_property(&mismatch, CUP, &address("cup"), GRIP)
                    .is_err()
            );
        }
        book.objects.get_mut(&CUP).unwrap().slot = Some(1);
        assert!(
            book.bind_grab_property(&policy, CUP, &address("cup"), GRIP)
                .is_err()
        );
        assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Unavailable);
    }

    #[test]
    fn stale_binding_cannot_reuse_an_occupied_id_or_an_old_claim() {
        let policy = registry(Access::Public, Access::Public, Some(pickup()), 1);
        let other = registry(Access::Public, Access::Public, Some(pickup()), 2);
        let mut book = Interactions::default();
        assert!(book.advertise(contact(CHAIR, Use::Sit)));
        book.bind_property(&policy, CHAIR, &address("chair"))
            .unwrap();
        assert_eq!(book.request(GUEST, CHAIR, Use::Sit), Claim::Ready);
        book.unbind_all_properties();
        assert_eq!(book.engage(GUEST, CHAIR, POINT), Claim::Unavailable);
        assert!(
            book.bind_property(&other, CHAIR, &address("chair"))
                .is_err()
        );
        assert_eq!(book.get(CHAIR).unwrap().reserved, Some(GUEST));
        book.release(GUEST, CHAIR);
        book.bind_property(&policy, CHAIR, &address("chair"))
            .unwrap();
        book.remove_venue(ROOM);
        assert!(book.advertise(contact(CHAIR, Use::Sit)));
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Unavailable);
        book.objects.get_mut(&CHAIR).unwrap().point[0] += 0.1;
        assert!(
            book.bind_property(&policy, CHAIR, &address("chair"))
                .is_err()
        );
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Unavailable);
        book.objects.get_mut(&CHAIR).unwrap().point = POINT;
        book.bind_property(&policy, CHAIR, &address("chair"))
            .unwrap();
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Ready);
        assert!(book.advertise(contact(999, Use::Read)));
        assert_eq!(book.request(GUEST, 999, Use::Read), Claim::Ready);
        assert_eq!(book.engage(GUEST, 999, POINT), Claim::Ready);
    }

    #[test]
    fn venue_unbind_and_stale_rebind_deny_before_reservation() {
        let policy = registry(Access::Public, Access::Public, Some(pickup()), 1);
        let changed = registry_for(Access::Public, Access::Public, Some(pickup()), 1, 44);
        let mut book = Interactions::default();
        book.block_property_contact(CHAIR);
        assert!(book.advertise(contact(CHAIR, Use::Sit)));
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Unavailable);
        book.bind_property(&policy, CHAIR, &address("chair"))
            .unwrap();
        let mut next = contact(PAD, Use::Collect);
        next.venue = ROOM + 1;
        assert!(book.advertise(next));
        book.bind_property(&policy, PAD, &address("pad")).unwrap();
        assert!(book.property_allowed_actor(policy.known(OWNER).unwrap(), CHAIR, Use::Sit));
        assert!(!book.property_allowed_actor(changed.known(OWNER).unwrap(), CHAIR, Use::Sit));
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Ready);
        assert!(
            book.bind_property(&changed, CHAIR, &address("chair"))
                .is_err()
        );
        assert_eq!(book.engage(OWNER, CHAIR, POINT), Claim::Unavailable);
        assert!(
            book.bind_property(&changed, CHAIR, &address("chair"))
                .is_err()
        );
        book.release(OWNER, CHAIR);
        book.bind_property(&policy, CHAIR, &address("chair"))
            .unwrap();
        book.unbind_venue_properties(ROOM);
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Unavailable);
        assert_eq!(book.request(OWNER, PAD, Use::Collect), Claim::Ready);
        assert_eq!(book.engage(OWNER, PAD, POINT), Claim::Ready);
        book.bind_property(&policy, CHAIR, &address("chair"))
            .unwrap();
        assert_eq!(book.request(OWNER, CHAIR, Use::Sit), Claim::Ready);
    }

    #[test]
    fn a_physical_load_without_grab_authority_stays_on_its_support() {
        let policy = registry(Access::Public, Access::Public, None, 1);
        let mut book = Interactions::default();
        assert!(book.advertise(cup()));
        assert!(book.advertise(contact(PAD, Use::SetDown)));
        assert_eq!(book.request(OWNER, CUP, Use::Carry), Claim::Ready);
        assert_eq!(book.engage(OWNER, CUP, POINT), Claim::Ready);
        assert!(book.place(OWNER, CUP, PAD, POINT));
        assert!(
            book.bind_grab_property(&policy, CUP, &address("cup"), GRIP)
                .is_err()
        );
        assert!(!book.retrieve(OWNER, CUP, POINT));
        assert_eq!(book.on_surface(CUP), Some(PAD));
        assert_eq!(book.get(CUP).unwrap().occupant, None);
        assert_eq!(book.get(PAD).unwrap().occupant, Some(OWNER));
    }
}
