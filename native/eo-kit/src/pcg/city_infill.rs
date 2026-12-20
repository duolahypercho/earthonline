//! Secondary elevations for the generated San Francisco kit. Fit a small
//! native grammar to an exposed blank wall while keeping the primary
//! archetype, its floor stack and its existing door and window openings.

use crate::{
    classify::{self, Classified},
    elevation::{Part, Plan, resolve_elevation_raw},
    frame::{Edge, Frame},
    grammar::{Grammar, Module},
    pipeline::{KitWorld, LoadedRecord, is_blind_elevation},
    rng::hash_seed,
    street::edge_street_score,
};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    sync::atomic::{AtomicBool, Ordering},
};

static CITY_INFILL: AtomicBool = AtomicBool::new(false);
thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

pub fn set_city_infill(on: bool) {
    CITY_INFILL.store(on, Ordering::Relaxed);
}

pub fn city_infill_enabled() -> bool {
    !super::package::active()
        && OVERRIDE
            .get()
            .unwrap_or_else(|| CITY_INFILL.load(Ordering::Relaxed))
}

/// Keep a digest-pinned legacy cook or a matched comparison independent of
/// the live city's settings. Nested and concurrent cooks have their own scope.
pub fn with_city_infill<T>(on: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.set(self.0);
        }
    }
    let _restore = Restore(OVERRIDE.replace(Some(on)));
    run()
}

pub(crate) fn cache_tag() -> &'static str {
    if city_infill_enabled() {
        "pcg-city-infill-v2"
    } else {
        ""
    }
}

#[derive(Clone, Copy)]
struct Rhythm {
    name: &'static str,
    rule: &'static str,
    single: f64,
    wide: f64,
    blank: f64,
    sill: f64,
    reveal: f64,
    mullions: usize,
}

impl Rhythm {
    fn for_building(c: &Classified) -> Option<Self> {
        let historic = Self {
            name: "prewar-residential",
            rule: "{Single:6,Wide:2,Blank:1}+",
            single: 2.45,
            wide: 3.15,
            blank: 1.65,
            sill: 0.86,
            reveal: 0.16,
            mullions: 1,
        };
        let modern = Self {
            name: "postwar-residential",
            rule: "{Single:3,Wide:5,Blank:1}+",
            single: 2.65,
            wide: 3.45,
            blank: 1.8,
            sill: 0.94,
            reveal: 0.12,
            mullions: 1,
        };
        match c.archetype {
            classify::VICTORIAN_ROW
            | classify::EDWARDIAN_FLATS
            | classify::BAY_WINDOW_APARTMENT => Some(historic),
            classify::MIDCENTURY_STUCCO | classify::STUCCO_ROW => Some(if c.year_built < 1946.0 {
                historic
            } else {
                modern
            }),
            classify::SOMA_WAREHOUSE | classify::RETAIL_STRIP if c.has_retail_ground => {
                Some(Self {
                    name: "mixed-use-workspace",
                    rule: "{Single:2,Wide:6,Blank:1}+",
                    single: 3.1,
                    wide: 4.2,
                    blank: 2.1,
                    sill: 0.9,
                    reveal: 0.2,
                    mullions: 2,
                })
            }
            _ => None,
        }
    }
}

const MIN_DEPTH: f64 = 4.0;
const END_PIER: f64 = 0.9;
const MIN_EDGE: f64 = 4.5;
const MAX_EDGE: f64 = 32.0;
const MAX_EDGES: usize = 2;
// A punched aperture can carry several masonry bands, deep joinery,
// sill, blind and casing. Bound the total upper-floor holes, not just bays
// or wall length, even with the high-detail faces and structural bevels.
const MAX_OPENINGS_PER_EDGE: usize = 22;

fn clear_depth(frame: &Frame, edge: &Edge, world: &KitWorld) -> Option<f64> {
    if edge.index == frame.front_edge_index
        || edge.party
        || !(MIN_EDGE..=MAX_EDGE).contains(&edge.length)
        || !edge.convex_start
        || !edge.convex_end
    {
        return None;
    }
    // A rear yard can receive light when the mapped footprints establish
    // separation. Other blank elevations need a facing street or service way.
    if edge.role == "back" {
        return Some(MIN_DEPTH);
    }
    let street = edge_street_score(edge, &world.streets, MIN_EDGE)?;
    (street.distance <= 20.0).then_some((street.distance - 6.0).max(MIN_DEPTH))
}

/// Additional physical coverage in a native kit plan, from actual apertures
/// and glass parts. Aggregate this alongside the resident kit tile counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CityInfillCoverage {
    pub edges: usize,
    pub openings: usize,
    pub glass_parts: usize,
}

pub fn city_infill_coverage(plan: &Plan) -> CityInfillCoverage {
    let Some(edges) = plan
        .extra
        .get("pcgCityInfill")
        .and_then(|m| m["edges"].as_array())
    else {
        return CityInfillCoverage::default();
    };
    let selected = |index: usize| edges.iter().any(|e| e.as_u64() == Some(index as u64));
    let mut coverage = CityInfillCoverage::default();
    for edge in plan.edges.iter().filter(|e| selected(e.index)) {
        let openings = edge
            .openings
            .iter()
            .filter(|o| o.storey > 0 && o.type_ == "punched")
            .count();
        if openings != 0 {
            coverage.edges += 1;
            coverage.openings += openings;
        }
    }
    coverage.glass_parts = plan
        .parts
        .iter()
        .filter(|p| {
            p.edge.is_some_and(selected) && p.kind == "glass" && p.storey.is_some_and(|s| s > 0)
        })
        .count();
    coverage
}

/// The coarse rung drops the real frame ring. Fill its cutout with the
/// original recessed glass instead of exposing a narrow view through the
/// building shell. Only the new infill panes use this geometry.
pub(crate) fn complete_coarse_glass(plan: &Plan, parts: &mut [Part]) {
    let Some(edges) = plan
        .extra
        .get("pcgCityInfill")
        .and_then(|m| m["edges"].as_array())
    else {
        return;
    };
    let openings: std::collections::HashMap<_, _> = plan
        .edges
        .iter()
        .filter(|e| edges.iter().any(|v| v.as_u64() == Some(e.index as u64)))
        .flat_map(|e| &e.openings)
        .filter(|o| o.storey > 0 && o.type_ == "punched")
        .map(|o| (o.id.as_str(), o))
        .collect();
    for p in parts.iter_mut().filter(|p| p.kind == "glass") {
        let Some(opening) = p.meta["opening"].as_str().and_then(|id| openings.get(id)) else {
            continue;
        };
        p.s0 = opening.s0;
        p.s1 = opening.s1;
        p.y0 = opening.y0;
        p.y1 = opening.y1;
    }
}

pub(crate) struct Infill {
    rhythm: &'static str,
    edges: Vec<usize>,
}

impl Infill {
    pub(crate) fn record(self, plan: &mut Plan) {
        plan.extra.insert(
            "pcgCityInfill".into(),
            json!({"rhythm":self.rhythm,"edges":self.edges}),
        );
    }
}

pub(crate) fn prepare(
    spec: &mut Value,
    rec: &LoadedRecord,
    c: &Classified,
    frame: &Frame,
    world: &KitWorld,
    self_id: u32,
) -> Option<Infill> {
    if !city_infill_enabled()
        || rec.presidio
        || !rec.name.is_empty()
        || !rec.amenity.is_empty()
        || crate::fillmore_geary_buildings::is_corridor_building(&rec.id)
        || c.civic.as_ref().is_some_and(|p| {
            p.accessory || p.secondary || p.district.as_deref() == Some("Chinatown")
        })
        || frame.source_polygon.is_some()
        || !(2.0..=8.0).contains(&c.storeys)
        || world.occlusion.count() == 0
        || world.streets.count() == 0
    {
        return None;
    }
    let rhythm = Rhythm::for_building(c)?;
    let upper_storeys = spec.get("storeys")?.as_array()?.len().checked_sub(1)?;
    if upper_storeys == 0 {
        return None;
    }
    let window_limit = MAX_OPENINGS_PER_EDGE / upper_storeys;
    if window_limit == 0 {
        return None;
    }
    let modules = [
        Module {
            symbol: "Single",
            size: rhythm.single,
            scalable: true,
        },
        Module {
            symbol: "Wide",
            size: rhythm.wide,
            scalable: true,
        },
        Module {
            symbol: "Blank",
            size: rhythm.blank,
            scalable: true,
        },
    ];
    let grammar = Grammar::compile(rhythm.rule, &modules).ok()?;
    let mut candidates: Vec<_> = frame.edges.iter().filter(|e| e.role != "front").collect();
    candidates.sort_by(|a, b| b.length.total_cmp(&a.length).then(a.index.cmp(&b.index)));
    let mut edges = Vec::new();
    for edge in candidates {
        // A by-edge override is an existing decision; leave it and every
        // already-windowed elevation alone, including the lot-line pass.
        let key = edge.index.to_string();
        if spec["elevations"]["byEdge"].get(&key).is_some() {
            continue;
        }
        let raw = resolve_elevation_raw(spec, edge);
        if !is_blind_elevation(&raw) {
            continue;
        }
        let Some(depth) = clear_depth(frame, edge, world) else {
            continue;
        };
        if !frame.strip_clear(edge, END_PIER - 0.3, edge.length - END_PIER + 0.3, depth)
            || !world.occlusion.strip_clear(
                edge,
                END_PIER - 0.3,
                edge.length - END_PIER + 0.3,
                depth,
                self_id,
            )
        {
            continue;
        }
        let seed = hash_seed(&format!("{}|pcg-city-infill|{}", rec.id, edge.index));
        let Ok(fit) = grammar.fit(edge.length - 2.0 * END_PIER, seed) else {
            continue;
        };
        let windows = fit.spans.iter().filter(|s| s.symbol != "Blank").count();
        if windows == 0 {
            continue;
        }
        let kept = windows.min(window_limit);
        let mut ordinal = 0;
        let bays: Vec<_> = fit
            .spans
            .iter()
            .map(|span| {
                let width = span.end - span.start;
                if span.symbol == "Blank" {
                    return json!({"width":width,"window":"blind"});
                }
                // Keep the retained openings evenly distributed along the
                // elevation rather than clustering them at one corner.
                let draw = (ordinal + 1) * kept / windows > ordinal * kept / windows;
                ordinal += 1;
                if !draw {
                    return json!({"width":width,"window":"blind"});
                }
                let opening_width = width * if span.symbol == "Wide" { 0.65 } else { 0.48 };
                json!({"width":width,"openingWidth":opening_width,"storeys":["blind"]})
            })
            .collect();
        let mut entry = if raw.is_object() { raw } else { json!({}) };
        entry["endPier"] = json!(END_PIER);
        entry["window"] = json!("punched");
        entry["ground"] = json!("blind");
        entry["bays"] = json!(bays);
        entry["reveal"] = json!(rhythm.reveal);
        entry["windowSpec"] = json!({"sillHeight":rhythm.sill,"headClear":0.48,"frameWidth":0.06,"frameDepth":0.08,"mullions":rhythm.mullions,"transoms":0});
        entry["sill"] = json!({"height":0.06,"projection":0.04,"overhang":0.04,"profile":"sloped"});
        spec["elevations"]["byEdge"][key] = entry;
        edges.push(edge.index);
        if edges.len() == MAX_EDGES {
            break;
        }
    }
    (!edges.is_empty()).then_some(Infill {
        rhythm: rhythm.name,
        edges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        elevation::plan_elevation,
        frame::{FrameOptions, footprint_frame},
        mesh::{Clamp, Sink, emit_part},
        pipeline::{SourceRecord, loaded_record},
        street::{OcclusionIndex, StreetIndex},
    };

    #[test]
    fn pcg_city_infill_bounds_two_long_eight_storey_elevations() {
        let points = [0., 0., 32., 0., 32., 32., 0., 32.];
        let rec = loaded_record(
            &SourceRecord {
                key: "42",
                points: &points,
                building: "apartments",
                amenity: "",
                name: "",
                levels: Some(8.),
                height_raw: Some(25.6),
                area_raw: None,
                height: 25.6,
            },
            vec![],
        );
        let frame = footprint_frame(
            &rec.polygon,
            0,
            &FrameOptions {
                allowance: Some(0.9),
                ..Default::default()
            },
        )
        .unwrap();
        let roads = [
            [[-10., -8.], [42., -8.]],
            [[40., -10.], [40., 42.]],
            [[-10., 40.], [42., 40.]],
            [[-8., -10.], [-8., 42.]],
        ];
        let world = KitWorld {
            streets: StreetIndex::build(roads.iter().map(|r| ("residential", r.as_slice()))),
            occlusion: OcclusionIndex::build([(0, rec.polygon.clone(), rec.height)]),
        };
        let c = Classified {
            archetype: classify::MIDCENTURY_STUCCO,
            year_built: 1972.,
            storeys: 8.,
            height: 25.6,
            ..Default::default()
        };
        let mut spec = json!({"id":rec.id,"height":25.6,"storeys":vec![3.2;8],"parapet":false,"coping":false,"elevations":{"default":"blind","byEdge":{}}});
        let infill =
            with_city_infill(true, || prepare(&mut spec, &rec, &c, &frame, &world, 0)).unwrap();
        assert_eq!(infill.edges.len(), 2);
        let selected = infill.edges.clone();
        let mut plan = plan_elevation(&spec, &frame, 0.);
        infill.record(&mut plan);
        let coverage = city_infill_coverage(&plan);
        assert_eq!(coverage.edges, 2);
        assert!(coverage.openings <= MAX_EDGES * MAX_OPENINGS_PER_EDGE && coverage.openings >= 14);
        // Bound a high-detail worst-case aperture: three masonry bands of
        // at most 44 beveled triangles each, and up to 182 other triangles
        // for the frame, sash, sill, hood and glazing. There is also a last
        // masonry band per edge/storey (including the unopened ground).
        let upper_bound = coverage.openings * (3 * 44 + 182) + MAX_EDGES * 8 * 44;
        assert!(upper_bound <= 16_384, "{upper_bound} upper-bound triangles");
        let mut sink = Sink::default();
        let mut clamp = Clamp::new(&plan, &frame);
        for part in plan
            .parts
            .iter()
            .filter(|p| p.edge.is_some_and(|i| selected.contains(&i)))
        {
            emit_part(&mut sink, part, &mut clamp);
        }
        assert!(sink.triangles() <= 16_384);
        eprintln!(
            "two 32m infill elevations: {} apertures, {} emitted triangles, estimated maximum {upper_bound}",
            coverage.openings,
            sink.triangles()
        );
    }
}
