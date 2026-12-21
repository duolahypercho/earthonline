//! Opt-in building cook. Data owners supply one complete projected feature,
//! its survey overrides and a region profile. The normal kit planner chooses
//! street fronts and party walls, cuts openings and emits its material groups.

mod geometry;
pub(crate) mod city_infill;
pub(crate) mod opening_trim;
pub(crate) mod package;
mod region_detail;
mod roof;
pub use city_infill::{CityInfillCoverage, city_infill_coverage, city_infill_enabled, set_city_infill, with_city_infill};
pub use opening_trim::{opening_trim_levels, pcg_opening_trim_enabled, set_pcg_opening_trim, stamped_trim_levels};
pub use geometry::{Geometry, PartRange, cook};
pub use package::cook_package;

use crate::{
    archetypes,
    classify::{self, Classified, ClassifyInput},
    elevation::{PartArgs, Plan, plan_elevation},
    frame::{Frame, P2},
    grammar::{Grammar, Module},
    pipeline::{LoadedRecord, SourceRecord, loaded_record_at_scale},
    rng::hash_seed,
};
use eo_data::{
    lidar_buildings::{BuildingMassing, RoofForm},
    osm_buildings::Footprint,
};
use serde_json::{Value, json};

/// Inference priors in metres. No inferred value replaces a survey or tag.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub name: &'static str,
    pub storey: f64,
    pub typical_levels: usize,
    pub bay: f64,
    pub wall: &'static str,
    pub facade_rule: &'static str,
    pub seed: u32,
}

pub const SAN_FRANCISCO: Profile = Profile {
    name: "San Francisco",
    storey: 3.2,
    typical_levels: 2,
    bay: 2.8,
    wall: "painted-stucco",
    facade_rule: "{Window:4,Pair:1}+",
    seed: 0,
};

pub const BERLIN: Profile = Profile {
    name: "Berlin",
    storey: 3.0,
    typical_levels: 5,
    bay: 3.0,
    wall: "concrete-precast",
    facade_rule: "[Window,Pair]*,Window",
    seed: 0,
};

#[derive(Clone, Debug)]
pub struct Site {
    feature: Footprint,
    profile: Profile,
    survey: Option<BuildingMassing>,
    height_source: &'static str,
    bottom: f64,
    levels: Option<usize>,
    sf: bool,
    neighborhood: bool,
}

fn finish(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "brick" | "bricks" => "brick-running-bond",
        "concrete" => "concrete-precast",
        "stone" | "limestone" => "limestone-ashlar",
        "wood" | "timber" => "wood-siding",
        "metal" | "steel" | "zinc" => "standing-seam-metal",
        "plaster" | "stucco" | "render" => "painted-stucco",
        "roof_tiles" | "tiles" | "tile" => "clay-barrel-tile",
        "shingle" | "shingles" => "composition-shingle",
        "asphalt" | "bitumen" => "asphalt-roof",
        _ => return None,
    })
}

/// Build a regional record or enrich a local record without losing tenancy,
/// assessor data or surveyed street association. Heights are above terrain,
/// including the roof and any empty space below an elevated building part.
pub fn record(
    feature: Footprint,
    profile: Profile,
    local: Option<&LoadedRecord>,
    survey: Option<BuildingMassing>,
) -> Result<LoadedRecord, &'static str> {
    if !(2.4..=8.).contains(&profile.storey)
        || !(1.8..=8.).contains(&profile.bay)
        || !(1..=256).contains(&profile.typical_levels)
        || !crate::kit_material_kinds().contains_key(profile.wall)
    {
        return Err("invalid regional profile");
    }
    let levels = |tag: &str| feature.tag(tag).parse::<usize>().ok().filter(|n| *n <= 512);
    let n = levels("building:levels").filter(|n| *n > 0);
    let lower = levels("building:min_level").unwrap_or(0);
    let bottom = feature
        .metres("min_height")
        .unwrap_or(lower as f64 * profile.storey);
    let points: Vec<_> = feature.outer.iter().flatten().copied().collect();
    if points.len() < 6 || points.iter().any(|p| !p.is_finite()) {
        return Err("invalid footprint");
    }
    let key = feature.key.to_string();
    let mut rec = if let Some(source) = local {
        if source.key != key || feature.source != "osm/way" {
            return Err("unmatched survey");
        }
        source.clone()
    } else {
        // The external projector already returns physical metres.
        loaded_record_at_scale(
            &SourceRecord {
                key: &key,
                points: &points,
                building: feature.tag("building"),
                amenity: feature.tag("amenity"),
                name: feature.tag("name"),
                levels: n.map(|x| x as f64),
                height_raw: feature.metres("height"),
                area_raw: None,
                height: 0.,
            },
            vec![],
            1.,
        )
    };
    let count = n.or_else(|| {
        rec.recorded_storeys
            .filter(|v| *v >= 1. && *v <= 512.)
            .map(|v| v.round() as usize)
    });
    let levels = count
        .map(|v| {
            v.checked_sub(lower)
                .filter(|k| *k > 0)
                .ok_or("invalid minimum level")
        })
        .transpose()?;
    let roof = feature.metres("roof:height").unwrap_or(0.);
    let (height, height_source) = if let Some(m) = survey {
        (m.ridge_h.max(m.eave_h) as f64, "lidar")
    } else if let Some(h) = feature.metres("height").filter(|h| *h > 0.) {
        (h, "osm-height")
    } else if let Some(n) = count {
        (profile.storey * n as f64 + roof, "inferred-levels")
    } else if local.is_some() {
        (rec.height, "inferred-local")
    } else {
        let n = match feature.tag("building") {
            "garage" | "garages" | "shed" | "warehouse" | "industrial" => 1,
            "house" | "detached" | "terrace" => 2,
            _ => profile.typical_levels,
        };
        (bottom + profile.storey * n as f64 + roof, "inferred-region")
    };
    if !(2.2..=2000.).contains(&(height - bottom)) {
        return Err("unusable building height");
    }
    if local.is_none() {
        rec.id = format!("{}/{}", feature.source, key);
    }
    rec.height = height;
    rec.stories = levels
        .unwrap_or_else(|| ((height - bottom) / profile.storey).round().max(1.) as usize)
        as f64;
    rec.height_guessed = height_source.starts_with("inferred");
    rec.pcg = Some(Box::new(Site {
        feature,
        profile,
        survey,
        height_source,
        bottom,
        levels,
        sf: local.is_some(),
        neighborhood: false,
    }));
    Ok(rec)
}

/// Explicit recipe for newly authored digest-pinned regional packages.
/// Existing packages keep the original `record` producer and geometry.
pub fn record_with_neighborhood(
    feature: Footprint,
    profile: Profile,
    local: Option<&LoadedRecord>,
    survey: Option<BuildingMassing>,
) -> Result<LoadedRecord, &'static str> {
    let mut rec = record(feature, profile, local, survey)?;
    rec.pcg.as_mut().ok_or("missing PCG site")?.neighborhood = true;
    Ok(rec)
}

/// Keep the source outline identity alongside the package-local record ids.
/// A regional prior alone cannot establish the height of a shared wall.
pub fn regional_occlusion(
    records: &[LoadedRecord],
    ranges: Option<&std::collections::BTreeMap<u64, [i32; 2]>>,
    measured: &std::collections::HashSet<u64>,
) -> Result<crate::street::OcclusionIndex, &'static str> {
    let mut index = crate::street::OcclusionIndex::build(
        records.iter().enumerate().map(|(i, r)| (i as u32, r.polygon.clone(), r.height)),
    );
    let Some(ranges) = ranges else { return Ok(index) };
    if ranges.len() != records.len() {
        return Err("graded roof coverage mismatch");
    }
    let mut groups = std::collections::HashMap::new();
    for (i, record) in records.iter().enumerate() {
        let site = record.pcg.as_deref().ok_or("missing regional site")?;
        let key = site.feature.key;
        let &range = ranges.get(&key).ok_or("missing graded roof range")?;
        if !site.neighborhood || site.sf || range[0] > range[1] {
            return Err("invalid graded roof recipe");
        }
        if measured.contains(&key)
            && matches!(site.height_source, "osm-height" | "inferred-levels")
            && let Some(parent) = &site.feature.parent
        {
            let id = i as u32;
            let group = *groups.entry(parent).or_insert(id);
            index.part_groups.insert(id, (group, range));
        }
    }
    Ok(index)
}

impl Site {
    pub(crate) fn classify(&self, rec: &LoadedRecord, mut input: ClassifyInput) -> Classified {
        let f = &self.feature;
        input.building = match f.tag("building:use") {
            "" => f.tag("building"),
            value => value,
        }
        .into();
        if let Some(shop) = f.tags.get("shop") {
            input.shop = shop.clone();
        }
        input.trade_source |= !input.shop.is_empty() || input.building == "retail";
        let mut c = if self.sf {
            classify::classify(&input)
        } else {
            classify::classify_v2_at_scale(&input, 1.)
        };
        c.record_id = rec.id.clone();
        c.seed = hash_seed(&format!("{}/{}", f.source, f.key)) ^ self.profile.seed;
        c.height = rec.height;
        c.height_source = self.height_source;
        c.storeys = rec.stories;
        c.presidio = rec.presidio && c.civic.is_none();
        c
    }

    pub(crate) fn elevation(
        &self,
        c: &Classified,
        frame: &Frame,
        ground: f64,
        neighbours: &crate::street::OcclusionIndex,
        self_id: u32,
    ) -> Option<(Value, Plan)> {
        let f = &self.feature;
        let p = self.profile;
        let detail = self.neighborhood.then(|| region_detail::Style::for_feature(f, p, c.seed));
        let height = c.height - self.bottom;
        let base = ground + self.bottom;
        if !base.is_finite() {
            return None;
        }
        let roof = roof::Roof::resolve(self, frame, height)?;
        let wall_top = height - roof.rise;
        let retail = c.has_retail_ground && self.bottom == 0.;
        let count = self
            .levels
            .unwrap_or_else(|| (wall_top / p.storey).round().max(1.) as usize);
        let max_count = (wall_top / 2.2).floor() as usize;
        if max_count == 0 {
            return None;
        }
        let count = count.min(max_count);
        let ground_height = if retail { 3.8 } else { p.storey };
        let ground_height = ground_height.min(wall_top - 2.2 * (count - 1) as f64);
        let story_modules = [
            Module {
                symbol: "Ground",
                size: ground_height,
                scalable: count == 1,
            },
            Module {
                symbol: "Upper",
                size: 2.2,
                scalable: true,
            },
        ];
        let rule = if count == 1 {
            "Ground".into()
        } else {
            format!("Ground,[Upper]{}", count - 1)
        };
        let floors = Grammar::compile(&rule, &story_modules)
            .ok()?
            .fit(wall_top + 1e-10, c.seed)
            .ok()?;
        let storeys: Vec<_> = floors
            .spans
            .iter()
            .enumerate()
            .map(|(i, s)| {
                json!({
                    "height":s.end.min(wall_top)-s.start,
                    "use":if i==0 && retail {"retail"}else if i==0 {"ground"}else{"upper"}
                })
            })
            .collect();

        // Use local architectural finishes when the pack supplies them.
        let local = self.sf.then(|| archetypes::spec_for(c.archetype, c, frame));
        let wall = finish(f.tag("building:material"))
            .or_else(|| local.as_ref()?.get("materials")?.get("wall")?.as_str())
            .or_else(|| detail.as_ref().map(|d| d.wall))
            .unwrap_or(p.wall);
        let roof_mat = finish(f.tag("roof:material")).unwrap_or(if roof.rise > 0. {
            "composition-shingle"
        } else {
            "membrane-roof"
        });
        let mut spec = json!({
            "id":c.record_id,"seed":c.seed,"height":wall_top,"storeys":storeys,
            "materials":{"wall":wall,"roof":roof_mat,"recess":wall,"parapet":wall},
            "parapet":false,"coping":false,"roof":{"sideFaces":false},
            "elevations":{"default":{"window":"blind","bays":[],"endPier":0.0},"byEdge":{}}
        });
        if !package::active() && crate::frontage_fit::current(&c.record_id).is_some() {
            spec["frontageKey"] = json!(c.record_id);
        }
        if let Some(d) = &detail {
            spec["materials"]["frame"] = json!(d.frame);
            spec["materials"]["trim"] = json!(d.trim);
            spec["materials"]["metal"] = json!("painted-steel-mid");
        }
        const SILL_HEIGHT: f64 = 0.08;
        let bay = detail.as_ref().map_or(p.bay, |d| d.bay);
        let pair_scale = detail.as_ref().map_or(1.45, |d| d.pair_scale);
        let facade_rule = detail.as_ref().map_or(p.facade_rule, |d| d.rule);
        let modules = [
            Module {
                symbol: "Window",
                size: bay,
                scalable: true,
            },
            Module {
                symbol: "Pair",
                size: bay * pair_scale,
                scalable: true,
            },
            Module {
                symbol: "Entry",
                size: 2.35,
                scalable: false,
            },
            Module {
                symbol: "Shop",
                size: 3.25,
                scalable: true,
            },
            Module {
                symbol: "Blank",
                size: bay * 0.85,
                scalable: true,
            },
        ];
        let modules = if detail.is_some() { &modules[..] } else { &modules[..4] };
        let typical = Grammar::compile(facade_rule, modules).ok()?;
        let entrance = Grammar::compile(
            if retail {
                "Shop*,Entry,Shop*"
            } else if detail.as_ref().is_some_and(|d| matches!(d.family, "campus-services" | "sports-hall" | "service-building")) {
                "{Window:1,Blank:5}*,Entry,{Window:1,Blank:5}*"
            } else {
                "Window*,Entry,Window*"
            },
            modules,
        )
        .ok()?;
        let mut balconies = vec![];
        for edge in &frame.edges {
            let end = 0.4;
            let width = edge.length - 2. * end;
            if width < 1.8 {
                continue;
            }
            let front = edge.index == frame.front_edge_index && self.bottom == 0. && !edge.party;
            let seed = c.seed.wrapping_add(edge.index as u32);
            let grammar = if front { &entrance } else { &typical };
            let Ok(fit) = grammar.fit(width, seed) else {
                continue;
            };
            // layout_bays centers any unspent span around the requested
            // bays. Legacy packages retain their original producer.
            let start = end + if detail.is_some() { fit.remaining * 0.5 } else { 0.0 };
            let mut bays = vec![];
            let mut shopfronts = vec![];
            for (index, span) in fit.spans.iter().enumerate() {
                let entry = span.symbol == "Entry";
                let lower = if entry {
                    "entrance"
                } else if span.symbol == "Shop" {
                    "storefront"
                } else if span.symbol == "Blank" {
                    "blind"
                } else {
                    "punched"
                };
                let upper = if span.symbol == "Blank" {
                    "blind"
                } else if span.symbol == "Pair" && detail.is_none() {
                    "ribbon"
                } else {
                    "punched"
                };
                let (s0, s1) = (start + span.start, start + span.end);
                let cover = if detail.is_some() {
                    if frame.strip_clear(edge, s0, s1, 2.0) {
                        neighbours.strip_top(edge, s0, s1, 2.0, self_id)
                    } else {
                        Some(f64::INFINITY)
                    }
                } else {
                    [0.05, 0.5, 0.95]
                        .into_iter()
                        .filter_map(|t| {
                            let (x, z) = edge
                                .basis
                                .at(start + span.start + t * (span.end - span.start), 0.1);
                            neighbours.cover_top(x, z, self_id)
                        })
                        .reduce(f64::max)
                };
                let rows: Vec<_> = floors
                    .spans
                    .iter()
                    .enumerate()
                    .map(|(i, floor)| {
                        // A window can clear a lower roof even when the floor
                        // itself is level with it. Keep entrances and fittings off
                        // the joint, and leave legacy floor-based clearance intact.
                        let blocked = cover.is_some_and(|h| match &detail {
                            Some(d) => i == 0 || self.bottom + floor.start + d.sill - SILL_HEIGHT < h + 0.3,
                            None => self.bottom + floor.start < h + 0.3,
                        });
                        if blocked {
                            "blind"
                        } else if i == 0 {
                            lower
                        } else {
                            upper
                        }
                    })
                    .collect();
                let mut bay = json!({"width":span.end-span.start,"storeys":rows});
                if let Some(d) = &detail {
                    let ratio = if span.symbol == "Pair" { d.pair_ratio } else { d.window_ratio };
                    bay["openingWidth"] = json!((span.end-span.start)*ratio);
                }
                bays.push(bay);
                if self.sf && front && span.symbol == "Shop" && cover.is_none() {
                    shopfronts.push(index);
                }
                if !edge.party
                    && cover.is_none()
                    && edge.convex_start
                    && edge.convex_end
                    && edge.allowance >= 0.8
                    && span.symbol == "Pair"
                    && f.tag("building") == "apartments"
                {
                    balconies.push((edge, index, s0 + 0.2, s1 - 0.2));
                }
            }
            let mut elevation = json!({
                "endPier":end,"bays":bays,"entranceSpec":{"width":1.6,"height":2.15,"recess":0.38},
                "windowSpec":{"widthRatio":0.61,"transoms":1,"frameDepth":0.1},
                "sill":{"height":0.1,"projection":0.09,"overhang":0.08},
                "reveal":0.22
            });
            if let Some(d) = &detail {
                elevation["windowSpec"] = json!({"sillHeight":d.sill,"headClear":0.45,"frameWidth":0.065,"frameDepth":0.095,"mullions":d.divisions,"transoms":0});
                elevation["sill"] = json!({"height":SILL_HEIGHT,"projection":0.06,"overhang":0.06,"profile":"sloped","slot":"trim"});
                elevation["reveal"] = json!(d.reveal);
            }
            if front || edge.street_return {
                elevation["cornice"] = json!({"height":0.23,"projection":0.22,"profile":"stepped"});
                elevation["base"] = json!({"height":0.34,"projection":0.05});
                if front && retail && ground_height >= 3.2 {
                    elevation["signband"] = json!({"height":0.43,"projection":0.09,"offset":0.1});
                    elevation["pilasters"] = json!({"width":0.22,"projection":0.12,"ends":true});
                    // Shade display windows only. Keep entrances and returns free.
                    if !shopfronts.is_empty() && edge.allowance >= 0.8 {
                        elevation["awnings"] = json!({
                            "bays":shopfronts,"projection":edge.allowance.min(1.1),
                            "drop":0.35,"valance":0.15
                        });
                    }
                } else {
                    elevation["surround"] = json!({"width":0.1,"projection":0.055});
                }
            }
            spec["elevations"]["byEdge"][edge.index.to_string()] = elevation;
        }
        let mut plan = plan_elevation(&spec, frame, base);
        plan.height = height;
        plan.envelope.height = height;
        plan.envelope.roof_top = height;
        plan.envelope.height_delta = 0.;
        plan.extra.insert(
            "archetype".into(),
            json!({"roofPlant":false,"pitched":roof.rise>0.}),
        );
        plan.extra.insert("pcg".into(),json!({"source":f.source,"key":f.key,"parent":f.parent,"tags":f.tags,
            "profile":p.name,"heightSource":self.height_source,"styleSource":if detail.is_some(){"inferred-neighborhood"}else{"inferred-region"},
            "requestedLevels":self.levels,"rule":facade_rule,"seed":p.seed,"minimumHeight":self.bottom,
            "roofSource":roof.source,"form":format!("{:?}",roof.form)}));
        if let Some(d) = &detail {
            plan.extra["pcg"]["neighborhoodFamily"] = json!(d.family);
        }
        if let Some((_, range)) = neighbours.part_groups.get(&self_id) {
            plan.extra["pcg"]["anchorRangeMm"] = json!(range);
        }
        if self.levels.is_some_and(|n| n != count) {
            plan.warnings
                .push(format!("only {count} levels fit below measured eaves"));
        }
        roof.apply(&mut plan, frame, &f.holes)?;
        for (edge, bay, s0, s1) in balconies {
            for i in 1..plan.storeys.len() {
                let y = base + plan.storeys[i].y0;
                let mut add = |kind: &str, slot: &str, a, b, lo, hi, w0, w1| {
                    plan.add_box(
                        &edge.basis,
                        PartArgs::new(kind, slot, a, b, y + lo, y + hi, w0, w1)
                            .edge(edge.index)
                            .storey(i as i64)
                            .bay(bay as i64),
                    );
                };
                add("balcony-slab", "base", s0, s1, -0.16, 0., 0., 0.8);
                add("balcony-rail", "metal", s0, s1, 1.02, 1.08, 0.74, 0.8);
                for s in [s0, s1 - 0.05] {
                    add("balcony-return", "metal", s, s + 0.05, 0., 1.08, 0., 0.74);
                }
                let n = ((s1 - s0) / 0.14).ceil() as usize;
                for j in 0..=n {
                    let s = s0 + (s1 - s0 - 0.025) * j as f64 / n as f64;
                    add(
                        "balcony-baluster",
                        "metal",
                        s,
                        s + 0.025,
                        0.,
                        1.02,
                        0.755,
                        0.78,
                    );
                }
            }
        }
        Some((spec, plan))
    }
}
