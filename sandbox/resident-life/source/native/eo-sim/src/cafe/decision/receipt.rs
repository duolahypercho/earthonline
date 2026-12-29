//! A paid ticket belongs to the guest's account, including while dormant.
//! Sequence numbers span restarts. Times are local to the originating run.
use super::*;
use crate::interaction::belonging;
use anyhow::{Result, ensure};
use serde::Deserialize;

const LIMIT: usize = 16;

/// A sale is recorded once, after stock and wallet commit. Subsequent
/// milestones are observations of that sale, never a second charge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CafeReceipt {
    pub serial: u64,
    pub guest: u32,
    pub worker: u32,
    /// Historical slot in the issuing run. Never use this to find a room after restart.
    pub venue: VenueId,
    /// Recorded at payment. A legacy receipt has no building witness.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "read_building")]
    pub building_id: Option<String>,
    /// A cup ID is reused on a later visit. The receipt key is (guest, serial).
    pub object: u64,
    pub item: MenuItem,
    pub ordered_s: f64,
    pub paid_s: f64,
    pub price_cents: u32,
    pub before_cents: u32,
    pub after_cents: u32,
    pub ready_s: Option<f64>,
    /// First observation of the guest's cup on their reserved pickup pad.
    pub handover_s: Option<f64>,
    /// The cup has cleared the counter in the guest's hand.
    pub pickup_s: Option<f64>,
    /// Completed simulation sips, excluding interrupted or unfinished ones.
    pub sips_s: Vec<f64>,
}

fn read_building<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Option<String>, D::Error> {
    // Only omission indicates the old format. A null cannot erase an address.
    String::deserialize(input).map(Some)
}

impl Account {
    pub(super) fn record_sale(
        &mut self,
        worker: u32,
        quote: Quote,
        before: u32,
        time: f64,
        building_id: &str,
    ) {
        let Some(ordered_s) = self.ordered_s.take() else {
            return;
        };
        let guest = self.decision.cid;
        if !quote.attended || worker == ID_NONE || worker == guest || self.decision.staff {
            return;
        }
        let serial = self.receipts.last().map_or(1, |r| r.serial + 1);
        if self.receipts.len() == LIMIT {
            self.receipts.remove(0);
        }
        self.receipts.push(CafeReceipt {
            serial,
            guest,
            worker,
            venue: self.decision.venue,
            building_id: Some(building_id.to_owned()),
            object: belonging(guest, Use::Carry),
            item: quote.item,
            ordered_s,
            paid_s: time,
            price_cents: quote.cents,
            before_cents: before,
            after_cents: self.decision.balance_cents,
            ready_s: None,
            handover_s: None,
            pickup_s: None,
            sips_s: Vec::new(),
        });
        self.current_receipt = true;
    }

    pub(super) fn receipt(&mut self) -> Option<&mut CafeReceipt> {
        if self.active && self.current_receipt && self.paid {
            self.receipts.last_mut()
        } else {
            None
        }
    }
}

impl Decisions {
    /// A ready ticket alone does not establish a handover. Observe the
    /// existing support after the interaction step assigns it to the guest.
    pub(super) fn observe_handovers(&mut self, venue: &Venue, objects: &Interactions) {
        let Some(counter) = &venue.counter else {
            return;
        };
        for cup in &counter.ready {
            let guest = cup.guest;
            let Some(r) = self.accounts.get_mut(&guest).and_then(Account::receipt) else {
                continue;
            };
            if r.handover_s.is_none()
                && r.venue == venue.id
                && r.ready_s.is_some()
                && objects.get(r.object).is_some_and(|o| {
                    o.venue == venue.id
                        && o.owner == Some(guest)
                        && o.occupant.is_none()
                        && !o.suspended
                })
                && objects
                    .on_surface(r.object)
                    .and_then(|id| objects.get(id))
                    .is_some_and(|s| {
                        s.venue == venue.id
                            && s.reserved == Some(guest)
                            && s.occupant == Some(guest)
                            && !s.suspended
                    })
            {
                r.handover_s = Some(self.time);
            }
        }
    }
}

impl LifeSim {
    /// Resolve an addressed sale against this map on demand. A room can arrive
    /// after the account is restored. Never infer a legacy address from a slot.
    pub fn cafe_receipt_venue(&self, receipt: &CafeReceipt) -> Option<VenueId> {
        self.receipt_address(receipt.building_id.as_deref()?).ok().flatten()
    }

    /// An unloaded room is valid history if the place catalog independently
    /// identifies the building. A loaded room must agree with that identity.
    fn receipt_address(&self, building: &str) -> Result<Option<VenueId>> {
        let key = building.trim_start_matches("sf-building-");
        ensure!(
            !key.is_empty() && key.trim() == key
                && (building == key || building.strip_prefix("sf-building-") == Some(key)),
            "invalid café receipt building"
        );
        let prefixed = format!("sf-building-{key}");
        // PlaceIndex falls back to the bare key for a missing prefixed key.
        // Inspect only exact matches in each branch so that a single place
        // returned through both aliases never looks like two tenants.
        let mut cafes = [key, prefixed.as_str()].into_iter()
            .flat_map(|name| {
                self.places.by_building(name).iter()
                    .filter_map(|&id| self.places.get(id))
                    .filter(move |p| p.building_id == name)
            })
            .filter(|p| p.kind == PlaceKind::Cafe);
        let cafe = cafes.next().filter(|_| cafes.next().is_none())
            .ok_or_else(|| anyhow::anyhow!("missing or ambiguous café receipt building"))?;
        let Some(id) = self.venues.by_building(key) else { return Ok(None) };
        let v = self.venues.get(id)
            .ok_or_else(|| anyhow::anyhow!("missing registered café receipt room"))?;
        ensure!(
            v.id == id && (v.building_id == key || v.building_id == prefixed)
                && v.kind == crate::venues::VenueKind::Cafe
                && v.cafe.is_some() && v.counter.is_some()
                && cafe_place(&self.places, v) == Some(cafe.id)
                && !self.venues.all().iter().any(|other| {
                    other.id != id && (other.building_id == key || other.building_id == prefixed)
                }),
            "conflicting café receipt room"
        );
        Ok(Some(id))
    }

    /// Most recent paid orders, oldest first. No result for a quote alone.
    pub fn cafe_receipts(&self, id: u32) -> &[CafeReceipt] {
        let book = &self.cafe_decisions;
        book.accounts
            .get(&id)
            .or_else(|| book.dormant.get(&id))
            .map_or(&[], |a| a.receipts.as_slice())
    }

    pub(crate) fn check_cafe_receipts(
        &self,
        id: u32,
        records: &[CafeReceipt],
        now: f64,
    ) -> Result<()> {
        let current = self.cafe_receipts(id);
        ensure!(
            now.is_finite() && records.len() <= LIMIT && (current.is_empty() || current == records),
            "invalid or conflicting café history"
        );
        let mut previous = None;
        for r in records {
            ensure!(
                r.guest == id
                    && r.worker < PLAYER_ACTOR_ID
                    && r.worker != id
                    && r.object == belonging(id, Use::Carry)
                    && r.venue != ID_NONE,
                "invalid café receipt identity"
            );
            if let Some(building) = r.building_id.as_deref() {
                self.receipt_address(building)?;
            } else {
                // Keep the original structural check for old snapshots only.
                // This does not establish the identity of a historical café.
                ensure!(
                    self.venues.get(r.venue)
                        .is_some_and(|v| v.cafe.is_some() && v.counter.is_some()),
                    "invalid legacy café receipt slot"
                );
            }
            ensure!(
                r.serial > 0 && r.serial < u64::MAX && previous.is_none_or(|n| r.serial == n + 1),
                "duplicate or missing café receipt"
            );
            previous = Some(r.serial);
            let base = match r.item {
                MenuItem::Espresso => 300,
                MenuItem::Cappuccino => 450,
            };
            ensure!(
                (base..=base + (Stock::REORDER_AT - 1 + 10) * 5).contains(&r.price_cents)
                    && r.price_cents % 5 == 0
                    && r.before_cents.checked_sub(r.price_cents) == Some(r.after_cents),
                "invalid café receipt amount"
            );
            // The next run may start at zero. Compare times only within
            // the same sale, never to a new clock or another receipt.
            ensure!(
                r.ordered_s >= 0.
                    && r.ordered_s <= r.paid_s
                    && r.paid_s.is_finite()
                    && r.handover_s
                        .is_none_or(|t| r.ready_s.is_some_and(|s| s <= t))
                    && r.pickup_s.is_none_or(|t| r.ready_s.is_some_and(|s| s <= t)
                        && r.handover_s.is_none_or(|s| s <= t))
                    && r.sips_s.len() <= if r.item == MenuItem::Cappuccino { 8 } else { 4 },
                "invalid café receipt milestones"
            );
            let mut last = r.paid_s;
            for time in [r.ready_s, r.handover_s, r.pickup_s].into_iter().flatten() {
                ensure!(
                    time.is_finite() && time >= last,
                    "invalid café receipt chronology"
                );
                last = time;
            }
            for &time in &r.sips_s {
                ensure!(
                    r.pickup_s.is_some() && time.is_finite() && time > last,
                    "invalid completed café sip"
                );
                last = time;
            }
        }
        Ok(())
    }

    /// Called after the wallet has been validated and restored. Historical
    /// sales cannot authorize a live pickup, order, or stock change.
    pub(crate) fn restore_cafe_receipts(&mut self, id: u32, records: Vec<CafeReceipt>) {
        if !records.is_empty() {
            let account = self
                .cafe_decisions
                .accounts
                .get_mut(&id)
                .expect("validated café account");
            account.receipts = records;
            account.current_receipt = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paid() -> (LifeSim, u32) {
        let (mut life, offer) = queued_guest();
        let id = offer.cid;
        let book = &mut life.cafe_decisions;
        let v = life.venues.get_mut(offer.venue).unwrap();
        let staff = &life.citizens[1];
        v.counter.as_mut().unwrap().barista = staff.id;
        book.account(staff, 1, life.seed)
            .begin(1, v, true, 0., HeldPropKind::None);
        book.time = 86_400.;
        book.order(v, &life.citizens[0]);
        assert!(book.accounts[&id].receipts.is_empty());
        let counter = v.counter.as_mut().unwrap();
        counter.work = Work::Order;
        counter.left = 0.05;
        book.accounts.get_mut(&id).unwrap().terminal_s = TERMINAL_CONTACT_S;
        book.time += 1.;
        book.work(v, 0.1);
        book.charge(v, id);
        assert_eq!(book.diagnostics.payments, 1);
        assert_eq!(book.accounts[&id].receipts.len(), 1);
        let receipt = &book.accounts[&id].receipts[0];
        assert_eq!(receipt.worker, staff.id);
        assert_eq!(receipt.building_id.as_deref(), Some(v.building_id.as_str()));
        assert_eq!(receipt.ordered_s, 86_400.);
        assert_eq!(receipt.paid_s, 86_401.);
        assert_eq!(receipt.before_cents, 900);
        assert_eq!(receipt.after_cents, 900 - receipt.price_cents);
        assert!(receipt.ready_s.is_none() && receipt.pickup_s.is_none());
        (life, id)
    }

    #[test]
    fn receipt_round_trip_is_guest_bound_and_independent_of_the_next_clock() {
        let (life, id) = paid();
        let bytes = serde_json::to_vec(life.cafe_receipts(id)).unwrap();
        let records: Vec<CafeReceipt> = serde_json::from_slice(&bytes).unwrap();
        let (mut fresh, offer) = queued_guest();
        assert_eq!(offer.cid, id);
        fresh
            .cafe_decisions
            .accounts
            .get_mut(&id)
            .unwrap()
            .finish(0.);
        fresh.check_cafe_receipts(id, &records, 0.).unwrap();
        let mut bad = records.clone();
        bad[0].after_cents += 1;
        assert!(fresh.check_cafe_receipts(id, &bad, 0.).is_err());
        bad = records.clone();
        bad[0].sips_s.push(86_405.);
        assert!(fresh.check_cafe_receipts(id, &bad, 0.).is_err());
        bad = records.clone();
        bad.push(records[0].clone());
        assert!(fresh.check_cafe_receipts(id, &bad, 0.).is_err());
        assert!(fresh.check_cafe_receipts(id + 1, &records, 0.).is_err());
        fresh.restore_cafe_receipts(id, records);
        assert_eq!(serde_json::to_vec(fresh.cafe_receipts(id)).unwrap(), bytes);
        assert!(
            fresh
                .cafe_decisions
                .accounts
                .get_mut(&id)
                .unwrap()
                .receipt()
                .is_none()
        );
        assert!(fresh.check_cafe_receipts(id, &[], 0.).is_err());
    }

    #[test]
    fn receipt_follows_building_across_reordered_and_delayed_rooms() {
        let (life, id) = paid();
        let records = life.cafe_receipts(id);
        let sale = &records[0];
        let (_, mut fresh, _, at) = crate::cafe::tests::town_seed(9., 5);
        let record = crate::cafe::tests::record();
        fresh.venues = crate::venues::VenueRegistry::new();
        let other = fresh.venues.register(record.layout("other", "Other café", &at));
        assert_eq!(other, sale.venue);
        fresh.check_cafe_receipts(id, records, 0.).unwrap();
        assert_eq!(fresh.cafe_receipt_venue(sale), None);
        let moved = fresh.venues.register(record.layout("sf-building-cafe", "Corner café", &at));
        assert_ne!(moved, sale.venue);
        fresh.check_cafe_receipts(id, records, 0.).unwrap();
        assert_eq!(fresh.cafe_receipt_venue(sale), Some(moved));
        let mut places = fresh.places.all().to_vec();
        places[0].building_id = "sf-building-cafe".into();
        fresh.places = std::sync::Arc::new(PlaceIndex::from_places(places));
        fresh.check_cafe_receipts(id, records, 0.).unwrap();
        assert_eq!(fresh.cafe_receipt_venue(sale), Some(moved));
        fresh.venues.get_mut(moved).unwrap().counter = None;
        assert!(fresh.check_cafe_receipts(id, records, 0.).is_err());
        assert_eq!(fresh.cafe_receipt_venue(sale), None);
    }

    #[test]
    fn receipt_rejects_unknown_non_cafe_or_ambiguous_buildings() {
        let (mut life, id) = paid();
        let mut sale = life.cafe_receipts(id)[0].clone();
        let (_, mut fresh, _, _) = crate::cafe::tests::town_seed(9., 5);
        for building in ["", "sf-building-", "sf-building-sf-building-cafe", "home0", "other"] {
            sale.building_id = Some(building.into());
            assert!(fresh.check_cafe_receipts(id, &[sale.clone()], 0.).is_err());
        }
        let mut places = fresh.places.all().to_vec();
        let mut second = places[0].clone();
        second.building_id = "sf-building-cafe".into();
        places.push(second);
        fresh.places = std::sync::Arc::new(PlaceIndex::from_places(places));
        assert!(fresh.check_cafe_receipts(id, life.cafe_receipts(id), 0.).is_err());
        life.venues.get_mut(0).unwrap().building_id = "other".into();
        assert!(life.check_cafe_receipts(id, life.cafe_receipts(id), 0.).is_err());
    }

    #[test]
    fn legacy_receipts_remain_unattributed_and_byte_exact_after_a_new_sale() {
        let (mut life, id) = paid();
        let mut legacy = life.cafe_receipts(id)[0].clone();
        legacy.building_id = None;
        let original = serde_json::to_vec(&legacy).unwrap();
        let mut malformed = serde_json::to_value(&legacy).unwrap();
        assert!(malformed.get("building_id").is_none());
        malformed["building_id"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<CafeReceipt>(malformed).is_err());
        let records = vec![serde_json::from_slice(&original).unwrap()];
        let (_, fresh, _, _) = crate::cafe::tests::town_seed(9., 5);
        fresh.check_cafe_receipts(id, &records, 0.).unwrap();
        assert_eq!(fresh.cafe_receipt_venue(&records[0]), None);
        life.restore_cafe_receipts(id, records);
        let a = life.cafe_decisions.accounts.get_mut(&id).unwrap();
        a.ordered_s = Some(1.);
        a.decision.balance_cents = legacy.after_cents - legacy.price_cents;
        a.record_sale(legacy.worker, Quote {
            item: legacy.item, cents: legacy.price_cents, attended: true,
        }, legacy.after_cents, 2., "cafe");
        let history = life.cafe_receipts(id);
        assert_eq!(serde_json::to_vec(&history[0]).unwrap(), original);
        assert_eq!(history[1].serial, legacy.serial + 1);
        assert_eq!(life.cafe_receipt_venue(&history[1]), Some(legacy.venue));
        life.check_cafe_receipts(id, history, 0.).unwrap();
    }

    #[test]
    fn repeated_purchases_retain_only_the_latest_distinct_serials() {
        let (mut life, id) = paid();
        let a = life.cafe_decisions.accounts.get_mut(&id).unwrap();
        let first = a.receipts[0].clone();
        let quote = Quote {
            item: first.item,
            cents: first.price_cents,
            attended: true,
        };
        for i in 0..LIMIT {
            a.ordered_s = Some(i as f64);
            a.record_sale(
                first.worker, quote, first.before_cents, i as f64 + 1.,
                first.building_id.as_deref().unwrap(),
            );
        }
        let history = life.cafe_receipts(id);
        assert_eq!(history.len(), LIMIT);
        assert_eq!(history.first().unwrap().serial, 2);
        assert_eq!(history.last().unwrap().serial, LIMIT as u64 + 1);
        life.check_cafe_receipts(id, history, 0.).unwrap();
    }
}
