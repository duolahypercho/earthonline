//! Opt-in CPU provenance for one skin dispatch and the TLAS it populated.
//! The camera scatter is a separate asynchronous witness. The light field
//! consumes this frame's scene, but forward shading reads the previous feed.
use super::{Pair, SkinCand, SkinLayout, SkinPick, Source, probe::Stamp};
use crate::rt_scene::{RT_DYN_KIND_PERSON, encode_dyn_custom_data};
use serde_json::{Value, json};

pub(crate) struct Offer {
    pub(super) stamp: Stamp,
    pub(super) subject: Option<SkinCand>,
    pub(super) origin: &'static str,
    pub(super) source: Source,
    pub(super) before: Vec<SkinPick>,
    pub(super) layout: SkinLayout,
    pub(super) pair: Option<Pair>,
    pub(super) offered: bool,
    pub(super) distance: Option<f32>,
    pub(super) radius: f32,
}

pub(crate) struct Published {
    pub(crate) frame: u64,
    pub(crate) offer: Box<Offer>,
    pub(crate) picks: Vec<SkinPick>,
    pub(crate) static_count: usize,
    pub(crate) placed_count: usize,
    pub(crate) limit: u64,
    pub(crate) built: u64,
    pub(crate) extra: u64,
}

fn identity(c: SkinCand, p: &SkinPick) -> bool {
    (p.agent, p.model, p.pos) == (c.agent, c.model, c.pos)
}

impl Published {
    pub(super) fn subject_pick(&self) -> Option<SkinPick> {
        let c = self.offer.subject?;
        self.picks.iter().find(|p| identity(c, p)).copied()
    }

    fn decision(&self) -> &'static str {
        let o = &self.offer;
        let Some(c) = o.subject else { return "no_unique_subject" };
        if o.origin == "hero_claimed" { return "hero_claimed" }
        if c.player_center.is_none() || c.model != o.source.model { return "ordinary_agent_mesh" }
        if !o.source.enabled { return "rollback" }
        let Some(pair) = o.pair else { return "no_pair_plan" };
        if !o.distance.is_some_and(|d| d < o.radius) { return "outside_lod0" }
        if o.before.iter().any(|p| p.slot == pair.hero) { return "last_hero_occupied" }
        let Some(p) = o.before.iter().find(|p| identity(c, p)) else { return "no_skin_pick" };
        if p.lod != 1 || p.slot <= pair.hero || p.live.is_some() { return "ineligible_base_pick" }
        if !o.offered { return "not_offered" }
        if self.extra != 0 { return "admitted" }
        if pair.key.index_count / 3 == p.key.index_count / 3 { return "zero_delta" }
        "triangle_pressure"
    }

    pub(crate) fn json(&self) -> Value {
        let o = &self.offer;
        let mut trace = Value::Null;
        let picks: Vec<_> = self.picks.iter().enumerate().map(|(j, p)| {
            // Match the order of the identity-transform skin instances
            // between ordinary dynamic placements and the posed trees.
            let di = self.placed_count + j;
            let entry = json!({
                "agent_index":p.agent,"model":p.model,"position":p.pos,
                "slot":p.slot,"lod":p.lod,"vertices":p.key.vcount,
                "first_index":p.key.first_index,"indices":p.key.index_count,
                "triangles":p.key.index_count/3,"live_hero_vertices":p.live_vertex_count(),
                "instance_index":self.static_count + di,
                "instance_custom_data":encode_dyn_custom_data(di as u32),
                "geo_base":crate::rt_match::SKIN_GEO_FIRST + p.slot as usize,
                "kind":RT_DYN_KIND_PERSON,"geometry_index":0
            });
            if o.subject.is_some_and(|c| identity(c, p)) { trace = entry.clone(); }
            entry
        }).collect();
        let prior = o.subject.and_then(|c| o.before.iter().find(|p| identity(c,p)));
        let occupant = |slot| o.before.iter().find(|p| p.slot == slot).map(|p|
            json!({"agent_index":p.agent,"model":p.model,"slot":slot,"lod":p.lod,
                "triangles":p.key.index_count/3,"live_hero_vertices":p.live_vertex_count()}));
        let pair = o.pair.map(|pair| {
            let hero = occupant(pair.hero);
            let extra = prior.filter(|p| p.model == pair.model && p.lod == 1)
                .and_then(|p| (pair.key.index_count/3).checked_sub(p.key.index_count/3));
            json!({"hero_slot":pair.hero,"near_slot":pair.hero+1,
                "hero_free":hero.is_none(),"hero_before":hero,"near_before":occupant(pair.hero+1),
                "lod0_vertices":pair.key.vcount,"lod0_triangles":pair.key.index_count/3,
                "extra_needed":extra})
        });
        let charged = self.built.saturating_sub(self.extra);
        let skin: u64 = o.before.iter().map(|p| u64::from(p.key.index_count/3)).sum();
        json!({
            "scope":"CPU skin and TLAS encode. Camera scatter requires a separate current witness.",
            "rt_scene_frame":self.frame,"last_tlas_frame":self.frame,"stamp":o.stamp.json(),
            "player":o.subject.map(|c| json!({"agent_index":c.agent,"model":c.model,"position":c.pos})),
            "subject_origin":o.origin,"trace":trace,"picks":picks,
            "requested":o.source.enabled,"offered":o.offered,"decision":self.decision(),
            "camera_center_distance_m":o.distance,"lod0_radius_m":o.radius,
            "hero_slots":o.layout.hero_slots,"near_slots":o.layout.near_slots,
            "region_bytes_used":o.layout.words_used()*4,"pair":pair,
            "base_slot":prior.map(|p| p.slot),"base_triangles":prior.map(|p| p.key.index_count/3),
            "triangle_limit":self.limit,"skin_before":skin,"other_charged":charged.saturating_sub(skin),
            "charged_before":charged,"remaining_before":self.limit.saturating_sub(charged),
            "upgrade_triangles":self.extra,"charged_after":self.built,
            "remaining_after":self.limit.saturating_sub(self.built),
            "over_limit":self.built.saturating_sub(self.limit)
        })
    }
}
