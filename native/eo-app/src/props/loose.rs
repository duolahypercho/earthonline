//! Moving rigid pieces keep their registered source tile and arena addresses.
//! Residency is the union of static demand and current body demand. The
//! geometry, model selection, pose packing and GPU draw all stay shared.
use super::{
    DROP_M, Key, LOAD_M, LooseDrawn, LoosePose, LooseProps, PropsRuntime, RT_GONE_Y, Slot,
};
use eo_render::{props::GpuPropInstance, rt_scene::RtPropInstance};
use glam::{DVec3, Vec3};
use std::collections::{HashMap, HashSet};

#[cfg(test)]
mod tests;

pub(super) fn poses(props: &eo_player::breakaway::Breakaway, alpha: Option<f64>) -> Vec<LoosePose> {
    if !props.is_on() {
        return Vec::new();
    }
    props
        .loose()
        .iter()
        .filter_map(|l| {
            let (at, turn) = l.pose(alpha);
            (at.is_finite() && turn.is_finite()).then(|| LoosePose {
                id: l.id,
                key: (l.tile.x, l.tile.z),
                index: l.index,
                home: l.home.into(),
                home_yaw: l.home_yaw,
                at,
                turn,
            })
        })
        .collect()
}

impl LoosePose {
    fn at_home(&self, source: &GpuPropInstance) -> bool {
        let home = DVec3::from(source.pos.map(f64::from));
        home.distance(self.home) <= 0.01 && f64::from(source.yaw) == self.home_yaw
    }

    pub(super) fn owns(&self, parts: &[(u32, GpuPropInstance)]) -> bool {
        parts.first().is_some_and(|(_, g)| self.at_home(g))
            && parts
                .iter()
                .enumerate()
                .all(|(n, (slot, _))| !parts[..n].iter().any(|(i, _)| slot == i))
    }
}

impl LooseDrawn {
    pub(super) fn matches(&self, l: &LoosePose) -> bool {
        self.id == l.id
            && self.key == l.key
            && self.index == l.index
            && self.parts.first().is_some_and(|p| l.at_home(&p.cooked))
    }
}

impl LooseProps {
    pub(super) fn detached(&self, key: Key, part: u32) -> bool {
        self.0
            .iter()
            .any(|d| d.key == key && d.parts.iter().any(|p| p.slot == part))
    }

    // An arena address can be recycled for a later upload of the same key.
    // Invalidate the binding at eviction, even if no frame saw a gap.
    pub(super) fn forget(&mut self, key: Key) {
        self.0.retain(|d| d.key != key);
    }
}

pub(super) fn trace_source(
    rows: &[RtPropInstance],
    source: &GpuPropInstance,
) -> Option<(usize, RtPropInstance)> {
    let mut matches = rows.iter().enumerate().filter(|(_, r)| {
        r.model == source.model
            && r.pos == source.pos
            && r.yaw == source.yaw
            && r.scale == source.scale
            && r.variant == source.variant
    });
    let (index, &instance) = matches.next()?;
    matches.next().is_none().then_some((index, instance))
}

#[derive(Default)]
pub(super) struct MovingSources {
    pub(super) enabled: bool,
    eye: Vec3,
    bodies: usize,
    retained: usize,
}

impl MovingSources {
    pub(super) fn begin(&mut self, eye: Vec3, bodies: usize) {
        self.eye = eye;
        self.bodies = bodies;
        self.retained = 0;
    }

    /// A retained body can cross the tile boundary while the player's
    /// collision world still owns it. Keep precisely the existing source
    /// request; never request a copy of this mesh at its destination.
    pub(super) fn retain_sources(
        &mut self,
        eye: Vec3,
        loose: &[LoosePose],
        slots: &HashMap<Key, Slot>,
        wanted: &mut HashSet<Key>,
        parts: impl Fn(Key, u32) -> Option<Vec<(u32, GpuPropInstance)>>,
    ) {
        for p in loose {
            if wanted.contains(&p.key) {
                continue;
            }
            let reach = if slots.contains_key(&p.key) {
                DROP_M
            } else {
                LOAD_M
            };
            if p.at.distance_squared(eye.as_dvec3()) > f64::from(reach).powi(2) {
                continue;
            }
            let Some(group) = parts(p.key, p.index) else {
                continue;
            };
            if !p.owns(&group) {
                continue;
            }
            self.retained += usize::from(wanted.insert(p.key));
        }
    }
}

impl PropsRuntime {
    pub(crate) fn breakaway_coverage(&self) -> serde_json::Value {
        let mut value = self.moving.coverage(self.on, &self.loose, &self.slots);
        if self.on {
            let solids = crate::solids::prop_solids().get();
            value["signs"] = serde_json::Value::Array(self.loose.sign_anchors(
                self.moving.eye,
                &self.slots,
                self.moving.enabled,
                |key, index| solids?.drawn(key, index),
            ));
        }
        value
    }
}

impl MovingSources {
    fn coverage(
        &self,
        props_on: bool,
        loose: &LooseProps,
        slots: &HashMap<Key, Slot>,
    ) -> serde_json::Value {
        use serde_json::json;
        let mut parts = 0usize;
        let mut traced = 0usize;
        let mut tipped = 0usize;
        let mut sample = Vec::new();
        let mut owners = 0usize;
        for d in loose.0.iter().filter(|_| props_on && self.enabled) {
            let Some(Slot::Resident {
                at, n, rt_props, ..
            }) = slots.get(&d.key)
            else {
                continue;
            };
            let Some((position, _)) = d.pose else {
                continue;
            };
            if *at != d.at || d.parts.iter().any(|p| p.slot >= *n) {
                continue;
            }
            owners += 1;
            for p in &d.parts {
                parts += 1;
                let trace = match p.traced.and_then(|(index, _)| rt_props.get(index)) {
                    Some(r) if r.pos[1] == RT_GONE_Y => {
                        tipped += 1;
                        "tilted_excluded"
                    }
                    Some(r) => {
                        traced += 1;
                        match r.orientation {
                            eo_render::rt_scene::RtPropOrientation::Loose(_) => "rigid_candidate",
                            _ => "upright_candidate",
                        }
                    }
                    None => "no_unique_source",
                };
                if sample.len() < 8 {
                    sample.push(json!({"body":d.id,"tile":[d.key.0,d.key.1],"source":d.index,
                        "part":p.slot,"slot":d.at+p.slot,"model":p.cooked.model,
                        "variant":p.cooked.variant,"body_position":position.to_array(),"trace":trace}));
                }
            }
        }
        json!({"enabled":props_on && self.enabled,
            "bodies":self.bodies,"resident_bodies":owners,"resident_parts":parts,
            "unbound_bodies":self.bodies.saturating_sub(owners),
            "additional_source_tiles":self.retained,"trace_candidates":traced,
            "tilted_excluded":tipped,"sample":sample,
            "scope":"CPU bindings to original rigid prop slots. Unbound includes out of range, pending uploads and invalid source identity. Trace candidates are subject to ray scene reach."})
    }
}

impl LooseProps {
    /// Sample the same nearby readable plates in both modes. The optional post
    /// comes from the physics registration, never from a proximity guess.
    fn sign_anchors(
        &self,
        eye: Vec3,
        slots: &HashMap<Key, Slot>,
        enabled: bool,
        drawn: impl Fn(Key, u32) -> Option<Vec<(u32, GpuPropInstance)>>,
    ) -> Vec<serde_json::Value> {
        use serde_json::json;
        let mut plates = Vec::new();
        for (&key, slot) in slots {
            let Slot::Resident { at, n, signs, .. } = slot else {
                continue;
            };
            for sign in signs {
                let pos = sign.id.at.map(f32::from_bits);
                let dist = eye.distance_squared(pos.into());
                if sign.part < *n && dist.is_finite() {
                    plates.push((dist, key, sign.part, pos, *at, *n));
                }
            }
        }
        plates.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });
        plates.truncate(24);
        let mut result = Vec::with_capacity(plates.len());
        let mut seen = HashSet::new();
        let mut posts = HashMap::new();
        for (i, &(_, key, part, pos, at, n)) in plates.iter().enumerate() {
            if enabled && seen.insert(key) {
                // PropSolids::drawn is dense per tile. Each registered post
                // and its carried plates must address this resident upload.
                for source in 0..n {
                    let Some(parts) = drawn(key, source) else {
                        break;
                    };
                    let Some(&(post, g)) = parts.first() else {
                        continue;
                    };
                    if g.model != eo_props::Model::SignPost as u32
                        || parts.iter().any(|(idx, _)| *idx >= n)
                    {
                        continue;
                    }
                    for &(index, plate) in parts.iter().skip(1) {
                        let Some(row) = plates.iter().position(|&(_, k, p, xyz, _, _)| {
                            k == key && p == index && xyz == plate.pos
                        }) else {
                            continue;
                        };
                        let id = json!({"source":source,"part":post,"slot":at+post,"home":g.pos,"model":g.model,
                            "plate_model":plate.model, "plate_variant":plate.variant});
                        posts
                            .entry(row)
                            .and_modify(|x| *x = serde_json::Value::Null)
                            .or_insert(id);
                    }
                }
            }
            result.push(
                json!({"tile":[key.0,key.1],"part":part,"slot":at+part,"at":pos,
                "detached":self.detached(key, part),"post":posts.remove(&i)}),
            );
        }
        result
    }
}
