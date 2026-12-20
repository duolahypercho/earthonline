//! Card projection belongs to the CPU cook that owns the cut. Keep only the
//! resulting bounded plans and their exact BLAS ranges across publication.
use super::{
    Budget, Card, INCOMPLETE, MAX_SOURCES, MAX_TRIANGLES, NO_CLUSTERS, Plan, RESIDENT_CELLS,
    RESIDENT_TRIANGLES, RtGeom, RtKey, Source, Vec3,
};
use crate::scene::ObjectKind;
use serde_json::{Value, json};
use std::{mem::size_of, sync::Arc, time::Instant};

struct Entry {
    key: RtKey,
    geometry: RtGeom,
    min: Vec3,
    max: Vec3,
    plan: Arc<Plan>,
}

// Count the retained ranges, Arc payloads and reference counts, and the
// allocated card capacity. The fixed counters themselves live in Lighting.
const REFS: usize = size_of::<[usize; 2]>();
const FIRST: usize = size_of::<Budget>() + REFS;
const ENTRY: usize = size_of::<Entry>() + size_of::<Plan>() + REFS;

#[derive(Default)]
pub(crate) struct RegionalPlans {
    entries: Box<[Entry]>,
    enabled: bool,
    byte_limit: usize,
    bytes: usize,
    elapsed_us: u64,
    sources: usize,
    eligible: usize,
    triangles_charged: usize,
    cells: u64,
    fallback: Fallback,
}

#[derive(Default)]
struct Fallback {
    terrain: usize,
    unsupported: usize,
    disabled: usize,
    duplicate: usize,
    source_limit: usize,
    triangle_limit: usize,
    projection_limit: usize,
    byte_limit: usize,
    invalid: usize,
    no_clusters: usize,
}

// A valid prefix is insufficient. The claimed range will also be used for
// the BLAS and must be entirely inside the submitted slices.
fn in_source(source: Source<'_>, geometry: RtGeom) -> bool {
    let covers = |first: u32, origin: u32, len: u32, available: usize| {
        first
            .checked_sub(origin)
            .and_then(|start| start.checked_add(len))
            .is_some_and(|end| end as usize <= available)
    };
    covers(
        geometry.base_vertex,
        source.vertex_at,
        geometry.vertex_count,
        source.vertices.len(),
    ) && covers(
        geometry.first_index,
        source.index_at,
        geometry.index_count,
        source.indices.len(),
    )
}

impl RegionalPlans {
    pub(crate) fn prepare(
        source: Source<'_>,
        sources: impl IntoIterator<Item = (RtKey, RtGeom, Vec3, Vec3)>,
        max_bytes: usize,
    ) -> Self {
        let start = Instant::now();
        // The launch switch is installed before the first cut. The renderer
        // can still be waiting for its final shader specialization then.
        let mut result = Self {
            enabled: super::super::lumen_surface_cache_enabled(),
            byte_limit: max_bytes,
            ..Self::default()
        };
        let budget = Arc::new(Budget::default());
        let mut entries = Vec::<Entry>::new();
        for (key, geometry, min, max) in sources {
            result.sources += 1;
            let fallback = &mut result.fallback;
            if matches!(key, RtKey::Cell(..)) {
                fallback.terrain += 1;
                continue;
            }
            if !matches!(key, RtKey::StaticModel(_))
                || geometry.kind & 255 != ObjectKind::Kit as u32
            {
                fallback.unsupported += 1;
                continue;
            }
            result.eligible += 1;
            if !result.enabled {
                fallback.disabled += 1;
                continue;
            }
            if entries.len() >= MAX_SOURCES {
                fallback.source_limit += 1;
                continue;
            }
            let overhead = ENTRY + if entries.is_empty() { FIRST } else { 0 };
            let left = max_bytes - result.bytes;
            if overhead + size_of::<Card>() > left {
                fallback.byte_limit += 1;
                continue;
            }
            let triangles = geometry.index_count as usize / 3;
            if triangles > MAX_TRIANGLES
                || triangles > RESIDENT_TRIANGLES - result.triangles_charged
            {
                fallback.triangle_limit += 1;
                continue;
            }
            if result.cells >= RESIDENT_CELLS {
                fallback.projection_limit += 1;
                continue;
            }
            if triangles == 0
                || geometry.index_count % 3 != 0
                || !in_source(source, geometry)
                || !min.cmple(max).all()
                || !(max + min).is_finite()
                || !(max - min).is_finite()
                || min == max
            {
                fallback.invalid += 1;
                continue;
            }
            if entries.iter().any(|e| e.key == key) {
                fallback.duplicate += 1;
                continue;
            }
            // Failed projections release their residency reservation. Count
            // their work too so a series of refusals cannot restart the cap.
            result.triangles_charged += triangles;
            let Some(mut plan) = source.plan_limited(
                &budget,
                key,
                &[geometry],
                min,
                max,
                RESIDENT_CELLS - result.cells,
            ) else {
                fallback.source_limit += 1;
                continue;
            };
            result.cells += plan.reservation.cells;
            if plan.cards.is_empty() {
                match plan.reason {
                    INCOMPLETE => fallback.invalid += 1,
                    NO_CLUSTERS => fallback.no_clusters += 1,
                    _ => fallback.projection_limit += 1,
                }
                continue;
            }
            plan.cards.shrink_to_fit();
            let bytes = overhead + plan.cards.capacity() * size_of::<Card>();
            if bytes > left {
                fallback.byte_limit += 1;
                continue;
            }
            result.bytes += bytes;
            entries.push(Entry {
                key,
                geometry,
                min,
                max,
                plan: plan.into(),
            });
        }
        entries.sort_unstable_by_key(|e| e.key);
        result.entries = entries.into_boxed_slice();
        result.elapsed_us = start.elapsed().as_micros() as u64;
        result
    }

    pub(crate) fn get(
        &self,
        key: RtKey,
        geometry: RtGeom,
        min: Vec3,
        max: Vec3,
    ) -> Option<Arc<Plan>> {
        let index = self.entries.binary_search_by_key(&key, |e| e.key).ok()?;
        let entry = &self.entries[index];
        (entry.geometry == geometry && entry.min == min && entry.max == max)
            .then(|| entry.plan.clone())
    }

    pub(in super::super) fn budget(&self) -> Option<Arc<Budget>> {
        Some(self.entries.first()?.plan.reservation.budget.clone())
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn describe(&self) -> Value {
        let f = &self.fallback;
        json!({
            "enabled": self.enabled, "sources": self.sources, "eligible": self.eligible,
            "registered": self.entries.len(), "source_limit": MAX_SOURCES,
            "clusters": self.entries.iter().map(|e|e.plan.cards.len()).sum::<usize>(),
            "triangles": self.entries.iter().map(|e|e.plan.triangles).sum::<usize>(),
            "triangles_charged": self.triangles_charged, "triangle_limit": RESIDENT_TRIANGLES,
            "projected_cells": self.cells, "cell_limit": RESIDENT_CELLS,
            "bytes": self.bytes, "byte_limit": self.byte_limit, "elapsed_us": self.elapsed_us,
            "fallback": {
                "terrain": f.terrain, "unsupported": f.unsupported, "disabled": f.disabled,
                "source_limit": f.source_limit, "duplicate": f.duplicate,
                "byte_limit": f.byte_limit, "triangle_limit": f.triangle_limit,
                "projection_limit": f.projection_limit, "invalid": f.invalid,
                "no_clusters": f.no_clusters,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rt_gi::with_lumen_surface_cache, scene::Vertex};

    type Input = (RtKey, RtGeom, Vec3, Vec3);
    fn square(test: impl FnOnce(Source<'_>, Input)) {
        let vertices = [[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.]].map(|pos| Vertex {
            pos,
            normal: 0,
            color: 3 << 24,
        });
        let source = Source {
            vertices: &vertices,
            indices: &[0, 1, 2, 0, 2, 3],
            vertex_at: 20,
            index_at: 30,
        };
        let geometry = RtGeom {
            base_vertex: 20,
            vertex_count: 4,
            first_index: 30,
            index_count: 6,
            kind: ObjectKind::Kit as u32,
            material: 11,
        };
        test(
            source,
            (
                RtKey::StaticModel(19),
                geometry,
                Vec3::ZERO,
                Vec3::new(2., 2., 0.),
            ),
        );
    }

    #[test]
    fn lumen_surface_cache_regional_plans_are_bound_to_one_cut_and_exact_range() {
        square(|source, input @ (key, geometry, min, max)| {
            let prepare = || RegionalPlans::prepare(source, [input], 4096);
            let off = with_lumen_surface_cache(false, prepare);
            assert_eq!(off.bytes(), 0);
            assert_eq!(off.describe()["fallback"]["disabled"], 1);
            let plans = with_lumen_surface_cache(true, prepare);
            let plan = plans.get(key, geometry, min, max).unwrap();
            assert_eq!(plan.material_range, Some((14, 14)));
            assert_eq!(plan.cards.len(), 1);
            let changed = RtGeom {
                material: 12,
                ..geometry
            };
            assert!(plans.get(key, changed, min, max).is_none());
            assert!(plans.get(key, geometry, min, max + Vec3::X).is_none());
            assert!(
                plans
                    .get(RtKey::StaticModel(20), geometry, min, max)
                    .is_none()
            );
            let second = with_lumen_surface_cache(true, prepare);
            let budget = plans.budget().unwrap();
            assert!(plan.belongs_to(&budget));
            assert!(!plan.belongs_to(&second.budget().unwrap()));
            // Re-entering the same cut lends the immutable projection again.
            assert!(Arc::ptr_eq(
                &plan,
                &plans.get(key, geometry, min, max).unwrap()
            ));
            drop(plans);
            assert_eq!(budget.describe()["triangles"], 2);
            drop(plan);
            assert_eq!(budget.describe()["sources_including_pending"], 0);
            assert_eq!(second.describe()["registered"], 1);
        });
    }

    #[test]
    fn lumen_surface_cache_regional_caps_and_fallback_preserve_complete_plans() {
        square(|source, input @ (key, geometry, min, max)| {
            with_lumen_surface_cache(true, || {
                let size = RegionalPlans::prepare(source, [input], 4096).bytes();
                assert!(size > 0);
                let short = RegionalPlans::prepare(source, [input], size - 1);
                assert_eq!(short.describe()["fallback"]["byte_limit"], 1);
                assert_eq!(short.bytes(), 0);
                let inputs = [
                    (RtKey::Cell(0, 0), geometry, min, max),
                    (
                        RtKey::StaticModel(1),
                        RtGeom {
                            index_count: 9,
                            ..geometry
                        },
                        min,
                        max,
                    ),
                    (
                        RtKey::StaticModel(2),
                        RtGeom {
                            index_count: (MAX_TRIANGLES as u32 + 1) * 3,
                            ..geometry
                        },
                        min,
                        max,
                    ),
                    (
                        RtKey::StaticModel(3),
                        RtGeom {
                            vertex_count: 5,
                            ..geometry
                        },
                        min,
                        max,
                    ),
                    input,
                ];
                let plans = RegionalPlans::prepare(source, inputs, size);
                let report = plans.describe();
                assert_eq!(plans.bytes(), size);
                assert!(plans.get(key, geometry, min, max).is_some());
                assert_eq!(report["registered"], 1);
                assert_eq!(report["fallback"]["terrain"], 1);
                assert_eq!(report["fallback"]["invalid"], 2);
                assert_eq!(report["fallback"]["triangle_limit"], 1);
                let many =
                    (0..=MAX_SOURCES).map(|i| (RtKey::StaticModel(i as u32), geometry, min, max));
                let full = RegionalPlans::prepare(source, many, 1 << 20);
                assert_eq!(full.describe()["registered"], MAX_SOURCES);
                assert_eq!(full.describe()["fallback"]["source_limit"], 1);
                assert!(
                    full.cells <= RESIDENT_CELLS && full.triangles_charged <= RESIDENT_TRIANGLES
                );
                let budget = Arc::new(Budget::default());
                let rejected = source
                    .plan_limited(&budget, key, &[geometry], min, max, 1)
                    .unwrap();
                assert!(rejected.cards.is_empty());
                assert_eq!(budget.describe()["projected_cells"], 0);
            })
        });
    }
}
