//! Sandbox feed for the loaded shop test. This consumes the same walker's
//! contact book, shop admission, collision box, closer and latch as play.
//! No player, input event, clock cue or prearranged opening is present.
use super::{KitDoors, KitEntry, OpenHouse, angle, leaf_step, shop_open};
use anyhow::{Context, Result, ensure};
use eo_sim::{LifeSim, spatial::recorded::Map};
use glam::DVec3;
use serde_json::{Value, json};
use std::sync::Arc;

pub(crate) struct Swing {
    h: OpenHouse,
    tick: u64,
    changes: Vec<Value>,
    blocked: usize,
    open: usize,
    walkers: Vec<DVec3>,
}
impl Swing {
    pub(crate) fn new(entry: &KitEntry) -> Self {
        Self {
            h: OpenHouse {
                entry: Arc::new(entry.clone()),
                shell: 1,
                private_request: false,
                private_open: false,
                leaf: None,
                fraction: 0.,
                opening: false,
                blocked: false,
                held_shut: false,
                held_open: false,
                locked: false,
                shop_shut: false,
                resident: None,
                written: None,
                dirty: false,
            },
            tick: 0,
            changes: Vec::new(),
            blocked: 0,
            open: 0,
            walkers: Vec::new(),
        }
    }
    pub(crate) fn present(
        &mut self,
        life: &mut LifeSim,
        map: &Map,
        venue: u32,
        dt: f64,
    ) -> Result<f64> {
        ensure!(
            dt.is_finite() && dt > 0. && dt <= 0.05,
            "invalid door timestep"
        );
        let h = &mut self.h;
        let room = life
            .venues
            .get(venue)
            .context("missing room while advancing leaf")?;
        ensure!(
            room.building_id == h.entry.id,
            "changed shop at leaf: expected {}, got {}",
            h.entry.id,
            room.building_id
        );
        ensure!(
            crate::shops::is_shop(&h.entry),
            "unrecognized shop at leaf: walk-in shops enabled={}, plan={:?}",
            crate::shops::on(),
            h.entry.interior.template
        );
        h.shop_shut = room
            .counter
            .as_ref()
            .is_some_and(|s| s.day != eo_sim::cafe::Day::Open);
        h.locked = h.shop_shut;
        let request = life.interactions.door_request(venue).unwrap_or_default();
        let old = (h.resident, h.opening, h.blocked, h.fraction);
        h.resident = Some(request);
        self.walkers.clear();
        self.walkers.extend(
            life.citizens
                .iter()
                .filter(|c| c.materialized && c.y.is_finite())
                .filter(|c| {
                    (c.pos[0] - h.entry.leaf_mid[0]).abs() < 5.
                        && (c.pos[1] - h.entry.leaf_mid[1]).abs() < 5.
                })
                .map(|c| DVec3::new(c.pos[0], c.y, c.pos[1])),
        );
        h.opening = shop_open(h, None, &self.walkers);
        let (fraction, blocked) =
            leaf_step(&h.entry, h.fraction, h.opening, dt, None, &self.walkers);
        ensure!(
            h.fraction != 0. || fraction == 0. || request.actor.is_some() && request.open,
            "door started without an admitted resident"
        );
        h.fraction = fraction;
        h.blocked = blocked;
        let leaf = KitDoors::door_sample(h, h.shop_shut);
        let radians = map
            .door
            .observed_angle(leaf)
            .context("kit entry does not match observed swing")?;
        ensure!(
            (angle(fraction) - radians).abs() < 1e-6,
            "incorrect physical sample"
        );
        life.interactions.present_door(venue, Some(leaf));
        if old.0 != h.resident
            || old.1 != h.opening
            || old.2 != blocked
            || old.3 != fraction && (fraction == 0. || fraction == 1.)
        {
            self.changes.push(json!({"tick":self.tick,"request":request,"opening":h.opening,
                "blocked":blocked,"radians":radians,"shut":h.shop_shut,"latch":leaf.latch,
                "clearance_m":leaf.clearance,"passable":leaf.passable(),"nearby":self.walkers.len()}));
        }
        self.blocked += usize::from(blocked);
        self.open += usize::from(leaf.passable());
        self.tick += 1;
        Ok(radians)
    }
    pub(crate) fn receipt(&self) -> Value {
        json!({"building":self.h.entry.id,"initial_radians":0.0,"manual":false,"player":false,
            "source":"KitDoors shop target, swept walker box and measured latch",
            "samples":self.tick,"obstructed_samples":self.blocked,
            "passable_samples":self.open,"changes":self.changes})
    }
}
