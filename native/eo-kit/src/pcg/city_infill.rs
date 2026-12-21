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
    cache_tag_for(city_infill_enabled(), super::opening_trim::pcg_opening_trim_enabled())
}

fn cache_tag_for(city: bool, trim: bool) -> &'static str {
    if city && trim {
        "pcg-city-infill-v2|pcg-opening-trim-v4"
    } else if city {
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

    fn eight_storey_plan(base_y: f64, heights: Vec<f64>) -> (Plan, Frame, Vec<usize>) {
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
        let mut spec = json!({"id":rec.id,"height":25.6,"storeys":heights,"parapet":false,"coping":false,"elevations":{"default":"blind","byEdge":{}}});
        let infill =
            with_city_infill(true, || prepare(&mut spec, &rec, &c, &frame, &world, 0)).unwrap();
        assert_eq!(infill.edges.len(), 2);
        let selected = infill.edges.clone();
        let mut plan = plan_elevation(&spec, &frame, base_y);
        infill.record(&mut plan);
        (plan, frame, selected)
    }

    #[test]
    fn pcg_city_infill_bounds_two_long_eight_storey_elevations() {
        let (plan, frame, selected) = eight_storey_plan(0., vec![3.2; 8]);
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

    #[test]
    fn pcg_opening_trim_respects_lift_openings_and_fitted_glazing() {
        use crate::appearance::{building_appearance, pack_appearance, sill_rhythm};
        use crate::pcg::opening_trim::stamp;

        // Synthetic eight-storey fixture. Reproduce the local fourth upper
        // aperture interval [13.875, 15.6333] from the Market pilot without
        // making the fixture depend on external survey records.
        let mut heights = vec![3.178333333333333; 8];
        heights[0] = 3.4;
        heights[7] = 3.13;
        let (mut plan, frame, _) = eight_storey_plan(87.8227459847507, heights);
        let (sill, pitch) = sill_rhythm(&plan);
        let a = building_appearance("sf-building-42", &Classified::default(), 1972.);
        let age = pack_appearance(&a, plan.base_y, [16352., 16352.], sill, pitch);
        let check = |p: &Plan| {
            let packed = stamp(p, age);
            assert_eq!(&packed[..3], &age[..3]);
            assert!(packed[3] < 0. && packed[3].is_normal());
            assert_eq!(packed[3].to_bits() & 0xfffff, age[3] as u32);
            let code = (packed[3].to_bits() - 0xa000_0000) >> 20;
            let first = 2.75 + 0.25 * (code >> 7) as f32;
            let pitch = 2.5 + 0.125 * ((packed[1] as u32 >> 4) & 15) as f32;
            let mut courses = Vec::new();
            for i in 0..7 {
                if code & (1 << i) != 0 {
                    let y = f64::from(packed[2] + first + i as f32 * pitch);
                    assert!((y - p.base_y - p.storeys[i + 1].y0).abs() < 0.151);
                    for o in p.edges.iter().flat_map(|e| &e.openings) {
                        assert!(o.y1 < y - 0.12 || o.y0 > y + 0.07);
                    }
                    courses.push(y);
                }
            }
            courses
        };
        let old = plan.base_y + 3.15 + 3. * 3.65;
        assert!(plan.edges.iter().flat_map(|e| &e.openings).any(|o| {
            o.storey == 4 && (o.y0 - plan.base_y - 13.875).abs() < 0.001
                && o.y0 < old && o.y1 > old + 0.54
        }));
        let courses = check(&plan);
        assert!(courses.len() >= 3);
        assert!(courses.iter().any(|y| (*y - plan.base_y - 12.935).abs() < 0.151));

        // Both physical rungs must retain unobstructed glass. The coarse
        // panes expand to the authoritative opening, including its borders.
        for rung in [0, 2] {
            let parts = crate::lod::reduce_plan_to_lod(&plan, &frame, rung);
            let panes: Vec<_> = parts.iter().filter(|p| p.kind == "glass").collect();
            assert_eq!(panes.len(), city_infill_coverage(&plan).openings);
            for pane in panes {
                for &y in &courses {
                    assert!(pane.y1 < y - 0.12 || pane.y0 > y + 0.07);
                }
                if rung == 2 {
                    let id = pane.meta["opening"].as_str().unwrap();
                    let o = plan.edges.iter().flat_map(|e| &e.openings).find(|o| o.id == id).unwrap();
                    assert_eq!([pane.y0, pane.y1], [o.y0, o.y1]);
                }
            }
        }

        // A reveal on just one elevation and an independent transom
        // outside its parent opening each veto only their own course.
        let edge = plan.edges.iter_mut().find(|e| !e.openings.is_empty()).unwrap();
        let mut reveal = edge.openings[0].clone();
        reveal.id.push_str("-reveal");
        reveal.type_ = "reveal".into();
        reveal.y0 = courses[0] - 0.11;
        reveal.y1 = courses[0] - 0.10;
        edge.openings.push(reveal);
        assert_eq!(check(&plan).as_slice(), &courses[1..]);
        let mut transom = plan.parts.iter().find(|p| p.kind == "glass").unwrap().clone();
        transom.kind = "transom-glass".into();
        transom.y0 = courses[1] + 0.05;
        transom.y1 = courses[1] + 0.20;
        plan.parts.push(transom);
        assert_eq!(check(&plan).as_slice(), &courses[2..]);
        plan.parts.last_mut().unwrap().y0 = f64::NAN;
        assert_eq!(stamp(&plan, age), age);
        plan.parts.pop();
        plan.extra.remove("pcgCityInfill");
        assert_eq!(stamp(&plan, age), age);
    }

    #[test]
    fn pcg_opening_trim_preserves_verified_blind_returns_only() {
        use crate::appearance::{building_appearance, pack_appearance, sill_rhythm};
        use crate::pcg::opening_trim::stamp;
        let (mut plan, frame, selected) = eight_storey_plan(10., vec![3.2; 8]);
        // Supply the planner a blind return made of actual storey boxes.
        // The generic default side also contains entries and can use one
        // uninterrupted panel, neither of which is a registered band.
        let edge = frame.edges.iter().find(|e| !selected.contains(&e.index)).unwrap();
        let side = plan.edges.iter_mut().find(|e| e.index == edge.index).unwrap();
        side.openings.clear();
        plan.parts.retain(|p| p.edge != Some(edge.index));
        for floor in plan.storeys.clone() {
            let band = crate::elevation::PartArgs::new(
                "wall", "wall", 0., edge.length, plan.base_y + floor.y0, plan.base_y + floor.y1, -0.2, 0.,
            ).edge(edge.index).storey(floor.index as i64);
            plan.add_box(&edge.basis, band).unwrap();
        }
        let (first, pitch) = sill_rhythm(&plan);
        let appearance = building_appearance("sf-building-42", &Classified::default(), 1972.);
        let age = pack_appearance(&appearance, plan.base_y, [0., 0.], first, pitch);
        let tagged = stamp(&plan, age);
        assert_ne!(tagged, age);
        plan.materials.insert("wall".into(), "painted-stucco".into());
        let painted = crate::pipeline::fenestrate_blind_walls(
            &mut plan, &frame, &OcclusionIndex::build([(0, frame.polygon.clone(), 25.6)]), 0, 25.6,
        );
        assert!(!painted.is_empty() && painted.iter().all(|e| !selected.contains(e)));
        plan.extra.insert("fenestratedEdges".into(), json!(painted));
        let band = plan.parts.iter().position(|p| p.fenestration.is_some()).unwrap();
        assert_eq!(stamp(&plan, age), tagged, "a registered blank return hid the fitted side");
        let reject = |alter: fn(&mut Plan, usize)| {
            let mut other = plan.clone();
            alter(&mut other, band);
            assert_eq!(stamp(&other, age), age);
        };
        reject(|p, i| { p.parts.remove(i); });
        reject(|p, i| p.parts.push(p.parts[i].clone()));
        reject(|p, i| p.parts[i].fenestration.as_mut().unwrap().u[1] = f64::NAN);
        reject(|p, i| p.parts[i].fenestration.as_mut().unwrap().v[0] += 0.3);
        reject(|p, i| p.parts[i].y0 -= 0.35);
        reject(|p, i| p.parts[i].s1 -= 0.35);
        reject(|p, i| p.parts[i].w0 = f64::INFINITY);
        reject(|p, i| {
            let e = p.parts[i].edge;
            p.parts.retain(|part| part.edge != e || part.fenestration.is_none());
        });
        reject(|p, i| {
            p.extra.get_mut("pcgCityInfill").unwrap()["edges"][0] = json!(p.parts[i].edge);
        });
        reject(|p, _| { p.extra.remove("fenestratedEdges"); });
        reject(|p, i| {
            let mut pane = p.parts.iter().find(|v| v.kind == "glass").unwrap().clone();
            pane.edge = p.parts[i].edge;
            p.parts.push(pane);
        });
    }

    #[test]
    fn pcg_opening_trim_rejects_used_paint_and_unmatched_records() {
        use crate::appearance::{building_appearance, pack_appearance, sill_rhythm};
        use crate::pcg::opening_trim::stamp;
        let (mut plan, _, _) = eight_storey_plan(10., vec![3.2; 8]);
        let (first, pitch) = sill_rhythm(&plan);
        let a = building_appearance("sf-building-42", &Classified::default(), 1972.);
        let age = pack_appearance(&a, 10., [0., 0.], first, pitch);
        let tagged = stamp(&plan, age);
        assert!(tagged[3] < 0.);
        assert_eq!(stamp(&plan, tagged), tagged);
        for origin in [0., 1., 1024., 1025.5, 1_048_576.] {
            let mut invalid = age;
            invalid[3] = origin;
            assert_eq!(stamp(&plan, invalid), invalid);
        }
        for cell in [1025u32, 524800, 1048575] {
            let mut valid = age;
            valid[3] = cell as f32;
            let saved = stamp(&plan, valid);
            let restored = f32::from_le_bytes(saved[3].to_le_bytes());
            assert!(restored < 0. && restored.is_normal());
            assert_eq!(restored.to_bits() & 0xfffff, cell);
            assert_eq!(restored.to_bits() >> 20, tagged[3].to_bits() >> 20);
        }

        let slot = crate::lod::FENESTRATED_WALL_SLOT;
        plan.materials.insert(slot.into(), "painted-stucco+fenestrated".into());
        assert_eq!(stamp(&plan, age), tagged, "reserved far slot alone is harmless");
        let wall = plan.parts.iter().position(|p| p.kind == "wall").unwrap();
        let plain = plan.parts[wall].clone();
        plan.parts[wall].slot = slot.into();
        assert_eq!(stamp(&plan, age), age);
        plan.parts[wall].slot = "other".into();
        plan.materials.insert("other".into(), "brick-common-bond+fenestrated@123456".into());
        assert_eq!(stamp(&plan, age), age);
        plan.parts[wall] = plain.clone();
        plan.parts[wall].fenestration = Some(crate::elevation::Fenestration {
            u: [0., 1.], v: [1., 2.], storeys: None,
        });
        assert_eq!(stamp(&plan, age), age);
        plan.parts[wall] = plain;
        let duplicate = plan.parts.iter().find(|p| p.kind == "glass").unwrap().clone();
        plan.parts.push(duplicate);
        assert_eq!(stamp(&plan, age), age, "a second pane claimed the same cut");
        plan.parts.pop();
        let glass = plan.parts.iter_mut().find(|p| p.kind == "glass").unwrap();
        glass.meta["opening"] = json!("not-a-planned-cut");
        assert_eq!(stamp(&plan, age), age, "unrelated glass is insufficient");
    }

    #[test]
    fn pcg_opening_trim_guards_physical_rungs_and_retail_without_rephasing() {
        use crate::appearance::{building_appearance, pack_appearance};
        use crate::elevation::PartArgs;
        use crate::pcg::opening_trim::{opening_trim_levels, stamp, stamped_trim_levels};

        let mut heights = vec![3.25; 8];
        heights[7] = 2.85;
        let (mut plan, frame, _) = eight_storey_plan(34., heights);
        let a = building_appearance("sf-building-42", &Classified::default(), 1972.);
        let age = pack_appearance(&a, plan.base_y, [-950., -1710.], 0.9, 3.25);
        let levels = opening_trim_levels(&plan, age);
        assert!(levels.len() >= 3);
        assert_eq!(levels[0], 37.25);
        assert_eq!(stamped_trim_levels(age), None, "eligibility is not a stamp");
        assert_eq!(stamped_trim_levels(stamp(&plan, age)).unwrap(), levels);

        // The midcentury front omits its retail fascia course. Its other
        // projecting slab ledges survive both physical rungs.
        plan.extra.insert("archetype".into(), json!({"retail": true}));
        let front = frame.edge_for_role("front").unwrap();
        let mut protected = Vec::new();
        for &level in &levels[1..] {
            let y = f64::from(level);
            let at = plan.add_box(
                &front.basis,
                PartArgs::new("string-course", "trim", 0., front.length, y - 0.08, y + 0.07, -0.01, 0.14)
                    .edge(front.index)
                    .meta(json!({"part":"slab-ledge"})),
            ).unwrap();
            protected.push(at);
        }
        for rung in [0, 2] {
            let parts = crate::lod::reduce_plan_to_lod(&plan, &frame, rung);
            assert_eq!(parts.iter().filter(|p| p.kind == "string-course").count(), protected.len());
        }
        let issued = |p: &Plan| stamped_trim_levels(stamp(p, age)).unwrap();
        assert_eq!(issued(&plan).as_slice(), &levels[1..]);
        let sign = f64::from(levels[1]);
        plan.add_box(
            &front.basis,
            PartArgs::new("signband", "trim", 0., front.length, sign - 0.45, sign, -0.01, 0.10)
                .edge(front.index),
        ).unwrap();
        assert_eq!(issued(&plan).as_slice(), &levels[2..]);
        plan.parts.pop();
        plan.parts[protected[0]].y0 += 0.03;
        assert_eq!(issued(&plan).as_slice(), &levels[2..]);
        for &at in &protected[1..] {
            plan.parts[at].y0 += 0.15;
            plan.parts[at].y1 += 0.15;
        }
        let guarded = stamp(&plan, age);
        assert_eq!(stamped_trim_levels(guarded), Some(Vec::new()));
        assert_eq!(guarded[3].to_bits() & 0xfffff, age[3] as u32);
        assert_eq!(&guarded[..3], &age[..3]);
        assert_eq!(stamp(&plan, guarded), guarded);
        let mut corrupt = guarded;
        corrupt[3] = f32::from_bits(guarded[3].to_bits() | (1 << 27));
        assert_eq!(stamped_trim_levels(corrupt), None, "nonzero phase cannot have an empty mask");
        plan.parts[protected[0]].y0 = f64::NAN;
        assert_eq!(stamp(&plan, age), age, "corrupt geometry keeps the original appearance");
        for kind in ["signband", "blade-sign", "canopy", "awning", "fascia"] {
            let part = &mut plan.parts[protected[0]];
            part.kind = kind.into();
            part.y0 = f64::NAN;
            assert_eq!(stamp(&plan, age), age, "invalid {kind} cannot suppress courses");
            let part = &mut plan.parts[protected[0]];
            part.y0 = part.y1 + 0.25;
            assert_eq!(stamp(&plan, age), age, "reversed {kind} cannot suppress courses");
        }
    }

    #[test]
    fn pcg_opening_trim_cook_cache_is_separate_only_for_infill() {
        assert_eq!(cache_tag_for(false, true), "");
        assert_eq!(cache_tag_for(false, false), "");
        assert_eq!(cache_tag_for(true, false), "pcg-city-infill-v2");
        assert_ne!(cache_tag_for(true, true), cache_tag_for(true, false));
        assert!(!cache_tag_for(true, true).is_empty());
    }
}
