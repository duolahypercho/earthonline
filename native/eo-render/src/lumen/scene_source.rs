//! Borrow the submitted render buffers only at registration. Retain no
//! vertices or indices. Every admission failure leaves ordinary RT intact.
#[cfg(test)]
#[path = "card_views.rs"]
mod card_views;
#[path = "scene_focus.rs"]
pub(super) mod focus;
#[path = "scene_region.rs"]
mod region;
pub(crate) use region::RegionalPlans;

use super::mesh_cards::{Card, build};
use crate::{
    rt_scene::{RtGeom, RtKey},
    scene::Vertex,
};
use glam::Vec3;
use serde_json::json;

pub(crate) const MAX_SOURCES: usize = 128;
const RESIDENT_TRIANGLES: usize = 3_000_000;
const RESIDENT_CELLS: u64 = 8_000_000;

// Reservations cover both resident sources and pending uploads. A canceled
// kit job returns its reservation when its prepared plan is dropped.
use std::sync::{Arc, Mutex};
#[derive(Debug, Default)]
struct Used {
    count: usize,
    diagnostics: usize,
    triangles: usize,
    cells: u64,
    refused: u64,
}
#[derive(Debug, Default)]
pub(super) struct Budget(Mutex<Used>);
impl Budget {
    pub(super) fn describe(&self) -> serde_json::Value {
        let s = self.0.lock().unwrap();
        json!({"sources_including_pending":s.count,"capacity":MAX_SOURCES,
            "projected_cells":s.cells,"projected_cell_limit":RESIDENT_CELLS,
            "triangles":s.triangles,"triangle_limit":RESIDENT_TRIANGLES,
            "skipped":s.diagnostics,"skipped_capacity":MAX_SOURCES,"refusals_total":s.refused})
    }
}
#[derive(Debug)]
struct Reservation {
    budget: Arc<Budget>,
    diagnostic: bool,
    triangles: usize,
    cells: u64,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut s = self.budget.0.lock().unwrap();
        if self.diagnostic {
            s.diagnostics -= 1;
            return;
        }
        s.count -= 1;
        s.triangles -= self.triangles;
        s.cells -= self.cells;
    }
}
impl Reservation {
    fn take(budget: &Arc<Budget>, triangles: usize) -> Option<Self> {
        let mut s = budget.0.lock().unwrap();
        let cells = (RESIDENT_CELLS - s.cells).min(MAX_PROJECTED_CELLS);
        if s.count >= MAX_SOURCES || s.triangles + triangles > RESIDENT_TRIANGLES || cells == 0 {
            s.refused += 1;
            return None;
        }
        s.count += 1;
        s.triangles += triangles;
        s.cells += cells;
        Some(Self {
            budget: Arc::clone(budget),
            diagnostic: false,
            triangles,
            cells,
        })
    }
    // A rejected plan keeps only its reason and source metadata. Keep the
    // diagnostic count bounded separately so skipped sources can never starve
    // valid later uploads of work, triangle or source slots.
    fn retain_diagnostic(&mut self) -> Option<()> {
        let mut s = self.budget.0.lock().unwrap();
        if s.diagnostics >= MAX_SOURCES {
            s.refused += 1;
            return None;
        }
        s.count -= 1;
        s.triangles -= self.triangles;
        s.cells -= self.cells;
        self.diagnostic = true;
        s.diagnostics += 1;
        Some(())
    }
    fn release_cells(&mut self, unused: u64) {
        self.budget.0.lock().unwrap().cells -= unused;
        self.cells -= unused;
    }
}
const MAX_PROJECTED_CELLS: u64 = 750_000;
const MAX_TRIANGLES: usize = 180_000;
const INCOMPLETE: &str = "incomplete source";
const NO_CLUSTERS: &str = "no supported clusters";

#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    pub vertices: &'a [Vertex],
    pub indices: &'a [u32],
    pub vertex_at: u32,
    pub index_at: u32,
}
#[derive(Debug)]
pub(crate) struct Plan {
    pub(super) cards: Vec<Card>,
    reservation: Reservation,
    pub(super) reason: &'static str,
    // True only when a competing reservation reduced the projection budget.
    limited_projection: bool,
    triangles: usize,
    dropped: usize,
    model: u32,
    kit: u32,
    material_range: Option<(u32, u32)>,
}
impl Plan {
    // A valid plan can be readmitted after another camera evicts it.
    // Retry a failed projection only when other owners limited its work.
    pub(crate) fn camera_eligible(&self) -> bool {
        !self.cards.is_empty() || self.limited_projection
    }

    pub(super) fn belongs_to(&self, budget: &Arc<Budget>) -> bool {
        Arc::ptr_eq(&self.reservation.budget, budget)
    }

    pub(super) fn describe(&self) -> serde_json::Value {
        json!({"result":self.reason,"triangles":self.triangles,"model_geometries":self.model,
            "kit_geometries":self.kit,"material_id_range":self.material_range,"projected_cells":self.reservation.cells,"dropped_per_source":self.dropped,
            "clusters":self.cards.len(),"interior_clusters":self.cards.iter().filter(|c|c.near!=0).count()})
    }
}
fn eligible(key: RtKey) -> bool {
    matches!(
        key,
        RtKey::Model(_) | RtKey::StaticModel(_) | RtKey::AuthoredDetail(_) | RtKey::Kit(..)
    )
}

impl Source<'_> {
    fn visit(
        self,
        geoms: &[RtGeom],
        visitor: &mut dyn FnMut([Vec3; 3], u32) -> Option<()>,
    ) -> Option<()> {
        for g in geoms {
            let base = g.base_vertex.checked_sub(self.vertex_at)? as usize;
            let first = g.first_index.checked_sub(self.index_at)? as usize;
            let count = g.index_count as usize;
            if count % 3 != 0 {
                return None;
            }
            for indices in self.indices.get(first..first + count)?.chunks_exact(3) {
                let vertex = |i: u32| {
                    if i < g.vertex_count {
                        self.vertices.get(base + i as usize)
                    } else {
                        None
                    }
                };
                let a = vertex(indices[0])?;
                let b = vertex(indices[1])?;
                let c = vertex(indices[2])?;
                let p = [a, b, c].map(|v| Vec3::from_array(v.pos));
                if !p.iter().all(|v| v.is_finite()) {
                    return None;
                }
                let id =
                    g.material
                        .checked_add(if g.kind & 255 == 5 { a.color >> 24 } else { 0 })?;
                visitor(p, id)?;
            }
        }
        Some(())
    }
    // Validate the exact stream before releasing an offscreen reservation.
    // A selected cell's triangles must belong to the registered world bounds.
    fn inspect(self, geoms: &[RtGeom], bounds: Option<(Vec3, Vec3)>) -> Option<(u32, u32)> {
        let mut materials = (u32::MAX, 0);
        self.visit(geoms, &mut |points, id| {
            if let Some((lo, hi)) = bounds
                && points
                    .iter()
                    .any(|p| !p.cmpge(lo).all() || !p.cmple(hi).all())
            {
                return None;
            }
            materials.0 = materials.0.min(id);
            materials.1 = materials.1.max(id);
            Some(())
        })?;
        (materials.0 <= materials.1).then_some(materials)
    }

    pub(super) fn plan(
        self,
        budget: Option<&Arc<Budget>>,
        key: RtKey,
        geoms: &[RtGeom],
        lo: Vec3,
        hi: Vec3,
    ) -> Option<Box<Plan>> {
        self.plan_limited(budget?, key, geoms, lo, hi, MAX_PROJECTED_CELLS)
    }

    fn plan_limited(
        self,
        budget: &Arc<Budget>,
        key: RtKey,
        geoms: &[RtGeom],
        lo: Vec3,
        hi: Vec3,
        cell_limit: u64,
    ) -> Option<Box<Plan>> {
        if !eligible(key) {
            return None;
        }
        let triangles: usize = geoms.iter().map(|g| g.index_count as usize / 3).sum();
        let mut reservation = Reservation::take(budget, triangles.min(MAX_TRIANGLES))?;
        if reservation.cells > cell_limit {
            reservation.release_cells(reservation.cells - cell_limit);
        }
        let materials = if triangles <= MAX_TRIANGLES {
            self.inspect(geoms, None)
        } else {
            None
        };
        self.project(reservation, geoms, lo, hi, triangles, materials)
    }

    fn project(
        self,
        reservation: Reservation,
        geoms: &[RtGeom],
        lo: Vec3,
        hi: Vec3,
        triangles: usize,
        materials: Option<(u32, u32)>,
    ) -> Option<Box<Plan>> {
        let mut plan = Box::new(Plan {
            reservation,
            cards: Vec::new(),
            reason: "triangle budget",
            limited_projection: false,
            triangles,
            dropped: 0,
            material_range: materials,
            model: geoms.iter().filter(|g| g.kind & 255 == 4).count() as u32,
            kit: geoms.iter().filter(|g| g.kind & 255 == 5).count() as u32,
        });
        let mut work = plan.reservation.cells;
        if plan.triangles > MAX_TRIANGLES {
            plan.reservation.release_cells(work);
            plan.reservation.retain_diagnostic()?;
            return Some(plan);
        }
        if plan.material_range.is_none() {
            plan.reason = INCOMPLETE;
            plan.reservation.release_cells(work);
            plan.reservation.retain_diagnostic()?;
            return Some(plan);
        }
        match build(
            lo,
            hi,
            |emit| self.visit(geoms, &mut |p, _| emit(p)),
            &mut work,
        ) {
            None => {
                plan.reason = "projection budget or invalid extent";
                plan.limited_projection = plan.reservation.cells < MAX_PROJECTED_CELLS;
            }
            Some((cards, _)) if cards.is_empty() => plan.reason = NO_CLUSTERS,
            Some((cards, dropped)) => {
                plan.cards = cards;
                plan.dropped = dropped;
                plan.reason = "registered"
            }
        }
        plan.reservation.release_cells(work);
        if plan.cards.is_empty() {
            plan.reservation.retain_diagnostic()?;
        }
        Some(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn vertex(x: f32, y: f32, z: f32, alpha: u8) -> Vertex {
        Vertex {
            pos: [x, y, z],
            normal: 0,
            color: (alpha as u32) << 24,
        }
    }
    fn geometry(kind: u32) -> RtGeom {
        RtGeom {
            base_vertex: 50,
            vertex_count: 8,
            first_index: 40,
            index_count: 12,
            kind,
            material: 49,
        }
    }
    #[test]
    fn lumen_surface_cache_rejected_plans_cannot_starve_a_complete_source() {
        let v = [
            vertex(0., 0., 0., 3),
            vertex(2., 0., 0., 3),
            vertex(2., 2., 0., 3),
            vertex(0., 2., 0., 3),
        ];
        let idx = [0, 1, 2, 0, 2, 3];
        let src = Source {
            vertices: &v,
            indices: &idx,
            vertex_at: 50,
            index_at: 40,
        };
        let budget = Arc::new(Budget::default());
        let request = |n: u32, count| {
            src.plan(
                Some(&budget),
                RtKey::Model(n),
                &[RtGeom {
                    index_count: count,
                    ..geometry(4)
                }],
                Vec3::ZERO,
                Vec3::new(2., 2., 0.),
            )
        };
        let skipped: Vec<_> = (0..MAX_SOURCES)
            .map(|i| request(i as u32, if i % 2 == 0 { 600_000 } else { 12 }).unwrap())
            .collect();
        assert!(request(400, 12).is_none());
        assert_eq!(budget.describe()["triangles"], 0);
        assert_eq!(budget.describe()["projected_cells"], 0);
        assert_eq!(budget.describe()["sources_including_pending"], 0);
        let valid = request(401, 6).unwrap();
        assert_eq!(valid.cards.len(), 1);
        assert_eq!(budget.describe()["skipped"], MAX_SOURCES);
        assert_eq!(budget.describe()["triangles"], 2);
        drop(skipped);
        assert_eq!(budget.describe()["skipped"], 0);
    }

    #[test]
    fn lumen_surface_cache_builds_separate_layers_and_retires_packed_kit_sources() {
        let v = [
            vertex(0., 0., 0., 17),
            vertex(2., 0., 0., 17),
            vertex(2., 2., 0., 17),
            vertex(0., 2., 0., 17),
            vertex(0., 0., 1., 21),
            vertex(2., 0., 1., 21),
            vertex(2., 2., 1., 21),
            vertex(0., 2., 1., 21),
        ];
        let idx = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let src = Source {
            vertices: &v,
            indices: &idx,
            vertex_at: 50,
            index_at: 40,
        };
        let (lo, hi) = (Vec3::ZERO, Vec3::new(2., 2., 1.));
        let key = RtKey::Kit(46, 0);
        let budget = Arc::new(Budget::default());
        assert!(src.plan(None, key, &[geometry(5)], lo, hi).is_none());
        assert!(
            src.plan(Some(&budget), RtKey::FarBox(3, 0), &[geometry(5)], lo, hi)
                .is_none()
        );
        assert_eq!(budget.describe()["sources_including_pending"], 0);
        let plan = src
            .plan(Some(&budget), key, &[geometry(5)], lo, hi)
            .unwrap();
        assert_eq!(plan.material_range, Some((66, 70)));
        assert_eq!(plan.kit, 1);
        assert_eq!(plan.cards.len(), 2);
        assert!(plan.cards.iter().all(|c| c.face == 5 && c.extent.z < 0.25));
        assert!(plan.cards.iter().any(|c| c.near > 0 && c.center.z < 0.2));
        assert!(plan.cards.iter().any(|c| c.near == 0 && c.center.z > 0.8));
        let outside = plan.cards.iter().find(|c| c.near == 0).unwrap();
        let inside = plan.cards.iter().find(|c| c.near > 0).unwrap();
        assert!(outside.score > inside.score && inside.score > 0.);

        let model = src
            .plan(
                Some(&budget),
                RtKey::StaticModel(2),
                &[geometry(4 | (1 << 31))],
                lo,
                hi,
            )
            .unwrap();
        assert_eq!(model.material_range, Some((49, 49)));
        assert_eq!(model.model, 1);
        assert_eq!(plan.cards[0].center, model.cards[0].center);
        assert_eq!(budget.describe()["sources_including_pending"], 2);
        // Both projections belong to one signed direction. An interior
        // depth remains accessible even with the exterior page resident.
        let mut state = super::super::Resident::default();
        let instance = super::super::Instance {
            slot: 5,
            custom: 0,
            min: lo,
            max: hi,
            owner: super::super::Owner::Static(key),
        };
        state.candidates.push(instance);
        state.plans.insert(key, plan.into());
        let words = state.directory(Vec3::ZERO);
        assert_eq!((state.pages, state.clustered, state.omitted), (7, 2, 0));
        let heads = (4 + super::super::SLOTS + super::super::MESHES * 12) as usize;
        let table = heads + super::super::PAGES as usize;
        let first = words[heads + 5] as usize;
        let second = words[table + 8 * (first - 1) + 7] as usize;
        assert_ne!(first, second);
        assert_eq!(words[table + 8 * (second - 1) + 7], 0);
        // Saturation drops the spare layer, never a different owner's head.
        state
            .candidates
            .extend((0..49).map(|i| super::super::Instance {
                slot: i + 10,
                owner: super::super::Owner::Static(RtKey::Model(i)),
                ..instance
            }));
        state.directory(Vec3::ZERO);
        assert_eq!((state.pages, state.clustered, state.omitted), (300, 1, 1));
        drop((state, model));
        assert_eq!(budget.describe()["projected_cells"], 0);
        assert_eq!(budget.describe()["triangles"], 0);
        let short = Source {
            vertices: &v[..4],
            ..src
        };
        let rejected = short
            .plan(Some(&budget), key, &[geometry(5)], lo, hi)
            .unwrap();
        assert!(rejected.cards.is_empty());
        assert_eq!(rejected.reason, "incomplete source");
    }

    #[test]
    fn lumen_surface_cache_refuses_incomplete_uploads_and_releases_pending_reservations() {
        let budget = Arc::new(Budget::default());
        let mut active = Vec::new();
        while let Some(item) = Reservation::take(&budget, MAX_TRIANGLES) {
            active.push(item);
            assert!(active.len() <= MAX_SOURCES);
        }
        assert!(active.len() >= 2);
        assert_eq!(budget.describe()["refusals_total"], 1);
        active.pop();
        assert!(Reservation::take(&budget, MAX_TRIANGLES).is_some());
        drop(active);
        assert_eq!(budget.describe()["sources_including_pending"], 0);
    }
}
