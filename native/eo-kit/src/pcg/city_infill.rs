//! Secondary elevations for the generated San Francisco kit. Fit a small
//! native grammar to an exposed blank wall while keeping the primary
//! archetype, its floor stack and its existing door and window openings.

use crate::{
    classify::{self, Classified},
    elevation::{Plan, resolve_elevation_raw},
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
        "pcg-city-infill-v1"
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

/// Reject another arm of the building's own footprint as well as other
/// buildings. Bounds in the elevation basis conservatively test overlap.
fn self_strip_clear(frame: &Frame, edge: &Edge, depth: f64) -> bool {
    frame
        .edges
        .iter()
        .filter(|e| e.index != edge.index)
        .all(|e| {
            let [a, b] = [e.start, e.end].map(|p| {
                let x = p.x - edge.start.x;
                let z = p.z - edge.start.z;
                [x * edge.u.x + z * edge.u.z, x * edge.n.x + z * edge.n.z]
            });
            a[0].max(b[0]) < END_PIER - 0.3
                || a[0].min(b[0]) > edge.length - END_PIER + 0.3
                || a[1].max(b[1]) < 0.0
                || a[1].min(b[1]) > depth
        })
}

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
        if !self_strip_clear(frame, edge, depth)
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
        let mut windows = 0;
        let bays: Vec<_> = fit
            .spans
            .iter()
            .map(|span| {
                let width = span.end - span.start;
                if span.symbol == "Blank" {
                    return json!({"width":width,"window":"blind"});
                }
                windows += 1;
                let opening_width = width * if span.symbol == "Wide" { 0.65 } else { 0.48 };
                json!({"width":width,"openingWidth":opening_width,"storeys":["blind"]})
            })
            .collect();
        if windows == 0 {
            continue;
        }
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
