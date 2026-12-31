//! Optional georeferenced observations for an isolated patch. Keep provenance
//! independent from defaults inferred by the regional rulebook.
use anyhow::{Result,ensure};
use eo_data::street_contract::BikeSeparationKind;
use eo_streetscape::{
    geom2d::{P2, arc_lengths, dist, dot, project_point_to_polyline, sample_polyline},
    ingest::{LaneRoleHint, RailwayKind, SourceBusStop, SourceNetwork, SourceOneway, SourceRailTrack, SourceWay},
};
use serde::Deserialize;
use std::{collections::{HashMap,HashSet},path::Path};

#[derive(Deserialize)]
struct ObservedBikeway {
    cnn: u64,
    class: u8,
    dir: String,
    line: Vec<P2>,
}

impl ObservedBikeway {
    // The survey's CNN runs along a street, not necessarily the direction of travel.
    // Require a one-way carriageway, a positive direction match and sustained proximity.
    fn supports_right_lane(&self, way: &SourceWay) -> bool {
        if self.cnn == 0 || self.class != 2 || self.line.len() < 2
            || way.points.len() < 2 || way.oneway != SourceOneway::Forward {
            return false;
        }
        let heading = match self.dir.as_str() {
            "W" => [-1., 0.], "E" => [1., 0.], "N" => [0., -1.], "S" => [0., 1.],
            _ => return false,
        };
        let lengths = arc_lengths(&way.points);
        let length = *lengths.last().unwrap();
        let survey_lengths = arc_lengths(&self.line);
        [0.25, 0.5, 0.75].iter().all(|fraction| {
            let (point, tangent) = sample_polyline(&way.points, &lengths, length * fraction);
            let Some((s, _, d, _)) = project_point_to_polyline(point, &self.line) else { return false; };
            let (_, survey_tangent) = sample_polyline(&self.line, &survey_lengths, s);
            d <= 5.0 && dot(tangent, heading) > 0.8 && dot(tangent, survey_tangent).abs() > 0.9
        })
    }
}

#[derive(Deserialize)]
struct BikewayObservations {
    observed: HashMap<String, ObservedBikeway>,
}

#[derive(Deserialize)]
struct TurnEvidence {
    sign: String,
    code: String,
    legend: String,
    direction: String,
    junction: u64,
    support: String,
    anchor: P2,
    face: P2,
    lane_arcs: Vec<u64>,
    via: P2,
}

#[derive(Deserialize)]
struct SurveyTurn {
    restriction: eo_streetscape::ingest::SourceTurnRestriction,
    evidence: Vec<TurnEvidence>,
}

#[derive(Deserialize)]
struct SurveyTurns {
    inventory_scope: String,
    proposals: Vec<SurveyTurn>,
}

impl SurveyTurn {
    fn verify_inventory(&self, data: &Observations) -> Result<()> {
        let r = &self.restriction;
        ensure!(!r.only && !r.id.is_empty() && r.from_way != r.to_way
            && data.ways.contains_key(&r.from_way) && data.ways.contains_key(&r.to_way)
            && data.osm.iter().any(|node| node.id == r.via_id.to_string() && node.point == r.pos),
            "unmatched survey turn {}", r.id);
        let mut signs = HashSet::new();
        ensure!(!self.evidence.is_empty(), "missing evidence {}", r.id);
        for e in &self.evidence {
            ensure!(signs.insert(&e.sign) && e.via == r.pos && !e.lane_arcs.is_empty()
                && self.evidence[0].junction == e.junction
                && self.evidence[0].lane_arcs == e.lane_arcs
                && self.evidence[0].code == e.code && self.evidence[0].direction == e.direction
                && matches!((e.code.as_str(),e.legend.as_str()),
                    ("R3-2","NO LEFT TURN (SYM)") | ("R3-1","NO RIGHT TURN (SYM)"))
                && data.posts.iter().any(|post| post.id == e.support && post.anchor == e.anchor
                    && post.plates.iter().any(|p| p["id"] == e.sign && p["label"] == e.legend
                        && p["record"] == "SFMTA"
                        && p["code"].as_str().and_then(|s| s.split('.').next()) == Some(&e.code)
                        && p["corner"].as_str().is_some_and(|s| s.contains(&e.direction))
                        && p["face"] == serde_json::json!(e.face)
                        && p["point"] == serde_json::json!(e.anchor))),
                "survey turn evidence is stale or conditional: {}", e.sign);
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct IndependentWalk {
    #[serde(default)]
    sidewalk_host: Option<String>,
    way: String,
    points: Vec<P2>,
}

#[derive(Deserialize,Default)]
pub struct Observations {
    #[serde(default)]
    independent_walks: Vec<IndependentWalk>,
    #[serde(skip)]
    alley: Option<std::path::PathBuf>,
    #[serde(skip)]
    turns: Vec<SurveyTurn>,
    #[serde(skip)]
    cycle_stops: Vec<eo_streetscape::ingest::SourceBicycleStop>,
    #[serde(skip)]
    service_turns: Vec<eo_streetscape::ingest::SourceServiceTurn>,
    #[serde(default)]
    #[serde(skip)]
    bike_observations: HashMap<String, ObservedBikeway>,
    pub(super) curb_profiles: HashMap<u64, eo_streetscape::ingest::ObservedSection>,
    #[serde(default)]
    junction_surveys: Vec<eo_streetscape::junction::registered::JunctionSurvey>,
    #[serde(default)]
    pub posts: Vec<Post>,
    #[serde(default)]
    trail_alignments: HashMap<String,Vec<P2>>,
    #[serde(default)]
    road_alignments: HashMap<String,Vec<P2>>,
    #[serde(default)]
    pub hardware: Vec<serde_json::Value>,
    #[serde(default)]
    pub inventory_version: Option<u32>,
    rails: Vec<Alignment>,
    pub gtfs: Vec<Stop>,
    pub osm: Vec<Node>,
    pub(super) ways: HashMap<String,HashMap<String,String>>,
    #[serde(default)]
    pub(super) survey_signs: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
pub struct Post {
    pub id:String,
    #[serde(default)]
    pub ped_attachment:Option<super::crossing_support::Attachment>,
    pub point:P2,
    pub anchor:P2,
    pub plates:Vec<serde_json::Value>,
    pub offset_m:f64,
    pub height_m:f64,
}
impl Post {
    /// Direction belongs to the surveyed plate, not to the shared text of a
    /// regulation. Opposite ends of a loading zone use different artwork.
    pub(super) fn panels(&self, survey:&[serde_json::Value])->anyhow::Result<Vec<serde_json::Value>> {
        let mut plates=self.plates.clone();
        for p in &mut plates {
            if p["record"]!="SFMTA" { continue; }
            let source=survey.iter().find(|q|q["asset_id"]==p["id"])
                .ok_or_else(||anyhow::anyhow!("missing sign source {}",p["id"]))?;
            let Some(arrow)=source["arrow_dir"].as_str().map(str::trim).filter(|x|!x.is_empty()) else {continue;};
            ensure!(matches!(arrow,"LEFT ARROW"|"RIGHT ARROW"|"DOWN ARROW") &&
                    source["sign_code"]==p["code"] &&
                    source["legend"].as_str().map(str::trim)==p["label"].as_str(),
                "unverified sign direction on {}", p["id"]);
            p["arrow_dir"]=serde_json::json!(arrow);
        }
        Ok(plates)
    }
}

#[derive(Deserialize)]
struct Alignment {
    id:String, points:Vec<P2>, level:i8, tags:HashMap<String,String>
}
#[derive(Deserialize)]
pub struct Stop {
    pub id:String, pub point:P2, pub d_m:f64,
    pub routes:Vec<(String,String)>,
}
#[derive(Deserialize)]
pub struct Node {
    #[serde(default)]
    pub id:String,
    pub point:P2,pub tags:HashMap<String,String>,
    pub d_m:f64,
}
#[derive(Deserialize)]
struct DetachedTraces {
    ways: HashMap<String,HashMap<String,String>>,
    trail_alignments: HashMap<String,Vec<P2>>,
}
impl Observations {
    pub fn load(file:Option<&Path>,center:P2)->Result<Self> {
        let Some(file)=file else{return Ok(Self::default())};
        let mut data: Self = serde_json::from_slice(&std::fs::read(file)?)?;
        data.cycle_stops=super::bicycle_stops::load(&file.with_extension("stop_controls.json"), &data)?;
        data.service_turns=super::service::load(&file.with_extension("service_turns.json"), &data)?;
        let detached=file.with_extension("alignment.json");
        if detached.try_exists()? {
            let extra: DetachedTraces=serde_json::from_slice(&std::fs::read(&detached)?)?;
            ensure!(extra.ways.len()==extra.trail_alignments.len(), "detached way set mismatch");
            for (id,points) in extra.trail_alignments {
                ensure!(extra.ways.contains_key(&id) && extra.ways.get(&id)==data.ways.get(&id),
                    "unmatched way tags for {id}");
                ensure!(data.trail_alignments.insert(id,points).is_none(),"repeated trail registration");
            }
        }
        let alley=file.with_extension("alley.json");
        if alley.try_exists()? {data.alley=Some(alley);}
        let bans = file.with_extension("restrictions.json");
        if bans.try_exists()? {
            let turns: SurveyTurns = serde_json::from_slice(&std::fs::read(bans)?)?;
            ensure!(turns.inventory_scope == "survey_signs","invalid survey scope");
            let mut ids = HashSet::new();
            for turn in &turns.proposals {
                ensure!(ids.insert(&turn.restriction.id), "duplicate survey turn");
                turn.verify_inventory(&data)?;
            }
            data.turns = turns.proposals;
        }
        let bikeway = file.with_extension("bikeway.json");
        if bikeway.try_exists()? {
            let evidence: BikewayObservations = serde_json::from_slice(&std::fs::read(bikeway)?)?;
            data.bike_observations = evidence.observed;
        }
        for (p,d) in data.gtfs.iter().map(|s|(s.point,s.d_m)).chain(data.osm.iter().map(|n|(n.point,n.d_m))) {
            ensure!((dist(p,center)-d).abs()<0.01,"observation window has different origin");
        }
        Ok(data)
    }
    // Validate the actual output including merged corridors. Do not silently
    // accept a stale lane id or a movement still served by the signal clock.
    pub fn check_turns(&self, contract: &eo_streetscape::contract::StreetContract) -> Result<()> {
        use eo_streetscape::contract::TurnMovement;
        let graph = &contract.traffic_graph;
        for s in &self.cycle_stops {
            ensure!(graph.lanes.iter().any(|l| l.id==s.lane_id && l.corridor_id==s.corridor_id
                && l.direction==s.direction && l.kind==eo_streetscape::section::StripKind::BikeOnly
                && matches!(l.approach_control,eo_streetscape::contract::ApproachControl::Stop{all_way:false,..})),
                "missing or stale bicycle STOP {}",s.plate_id);
        }
        for t in &self.service_turns {
            ensure!(graph.turn_arcs.iter().any(|a| a.from_lane_id==t.from_lane_id
                && a.to_lane_id==t.to_lane_id && a.junction_id==t.junction_id && a.movement==t.movement
                && !a.legal && graph.available_to_service(a.id,&t.agency,&t.route_id,&t.shape_id,&t.feed_sha256)
                && !graph.available_to_service(a.id,&t.agency,&t.route_id,"",&t.feed_sha256)),
                "missing or stale scheduled movement {}",t.id);
        }
        for turn in &self.turns {
            for e in &turn.evidence {
                let movement = if e.code == "R3-2" {TurnMovement::Left} else {TurnMovement::Right};
                for id in &e.lane_arcs {
                    let a = graph.turn_arcs.iter().find(|a| a.id == *id)
                        .ok_or_else(|| anyhow::anyhow!("missing survey arc {id}"))?;
                    let origin = graph.lanes.iter().find(|l| l.id == a.from_lane_id)
                        .ok_or_else(|| anyhow::anyhow!("missing approach for {id}"))?;
                    let mut approach = origin.centerline_3d.iter().rev();
                    let (Some(last),Some(prev)) = (approach.next(),approach.next()) else {
                        anyhow::bail!("short approach for {id}")
                    };
                    let d = [prev[0]-last[0],prev[2]-last[2]];
                    ensure!(!a.legal && a.junction_id == e.junction && a.movement == movement
                        && dot(d,e.face) > 0.7 * d[0].hypot(d[1])
                        && graph.turn_arcs.iter().any(|b| b.from_lane_id == a.from_lane_id && b.legal)
                        && !contract.signal_plans.iter().flat_map(|plan| &plan.phases).any(|p|
                            p.vehicle_movements.contains(id) || p.protected_turns.contains(id)
                                || p.permissive_turns.contains(id)),
                        "unresolved survey arc {id} for {}",e.sign);
                }
            }
        }
        Ok(())
    }
    pub fn is_surface(&self, stop:&Stop)->bool {
        stop.routes.iter().any(|(_,m)|matches!(m.as_str(),"3"|"5"|"11"))
            || (stop.routes.iter().any(|(_,m)|m=="0") && self.rails.iter().any(|r|r.level==0 &&
                project_point_to_polyline(stop.point,&r.points).is_some_and(|(_,_,d,_)|d<20.0)))
    }
    // The pavement was recorded separately, while the matching side on
    // its parallel road explicitly lacks an attached sidewalk. Never turn
    // an arbitrary crossing or an unsurveyed verge into a stand-alone path.
    fn separate_sidewalk(&self, src: &SourceNetwork, witness: &IndependentWalk) -> bool {
        let Some(key) = witness.sidewalk_host.as_ref() else { return false };
        let Some(road) = src.ways.iter().find(|w| &w.id == key) else { return false };
        let Some(tags) = self.ways.get(key) else { return false };
        if road.layer != 0 || road.bridge || road.tunnel || tags.get("highway") != Some(&road.highway) {
            return false;
        }
        let lengths = arc_lengths(&witness.points);
        let Some(&total) = lengths.last() else { return false };
        let mut side = 0i8;
        for f in [0.25, 0.5, 0.75] {
            let (p, tangent) = sample_polyline(&witness.points, &lengths, f * total);
            let Some((s, signed, offset, _)) = project_point_to_polyline(p, &road.points) else { return false };
            let right = signed > 0.;
            let expected = if right {1} else {-1};
            let direction = sample_polyline(&road.points, &arc_lengths(&road.points), s).1;
            if signed.abs() < 0.5 || offset > 18. || dot(tangent, direction).abs() < 0.94
                || (side != 0 && side != expected) {
                return false;
            }
            side = expected;
            let (local, opposite, width) = if right {
                ("sidewalk:right", "left", road.sidewalk_right_m)
            } else {
                ("sidewalk:left", "right", road.sidewalk_left_m)
            };
            if width != Some(0.) || !match tags.get(local).map(String::as_str) {
                Some("no" | "separate") => true,
                None => tags.get("sidewalk").is_some_and(|v| matches!(v.as_str(), "no" | "none" | "separate") || v == opposite),
                _ => false,
            } { return false; }
        }
        true
    }

    /// Restore unsimplified source samples only between registered, ordered anchors.
    /// Keep the source intersections, way orientation and municipal section data.
    pub fn restore_paths(&self, src:&mut SourceNetwork) -> Result<()> {
        src.bicycle_stops.clone_from(&self.cycle_stops);
        src.service_turns.clone_from(&self.service_turns);
        if let Some(file)=&self.alley {super::alley::apply(file, src, &self.ways)?;}
        for turn in &self.turns {
            let r = &turn.restriction;
            for id in [&r.from_way, &r.to_way] {
                ensure!(src.ways.iter().any(|w| w.id == *id),
                    "missing registered way {id} in {}",r.id);
            }
            if !src.turn_restrictions.iter().any(|other| !other.only && other.pos == r.pos
                && r.to_way == other.to_way && r.from_way == other.from_way) {
                ensure!(!src.turn_restrictions.iter().any(|other| other.id == r.id),
                    "conflicting registered turn {}", r.id);
                src.turn_restrictions.push(r.clone());
            }
        }
        let mut restored=HashSet::new();
        for way in &mut src.ways {
            let detail = if let Some(line)=self.trail_alignments.get(&way.id) {
                // A path can be paved or have no surface field. Restore its
                // ordered source nodes only under the matching use and material.
                ensure!(matches!(way.highway.as_str(),"path"|"footway")
                    && self.ways.get(&way.id).is_some_and(|tags|
                        tags.get("highway")==Some(&way.highway)
                            && tags.get("surface")==way.surface.as_ref()),
                    "unmatched pedestrian alignment {}",way.id);
                line
            } else if let Some(line)=self.road_alignments.get(&way.id) {
                ensure!(self.ways.get(&way.id).and_then(|tags|tags.get("highway"))==Some(&way.highway)
                    && !matches!(way.highway.as_str(),"path"|"footway"|"cycleway"|"steps"|"pedestrian"),
                    "unmatched drivable way {}",way.id);
                line
            } else {continue;};
            let anchors=&way.points;
            ensure!(anchors.len()>=2 && detail.len()>anchors.len()
                && anchors.first()==detail.first() && anchors.last()==detail.last()
                && detail.iter().flatten().all(|v|v.is_finite())
                && detail.windows(2).all(|pair|dist(pair[0],pair[1])>1e-5),
                "invalid or detached polyline {}",way.id);
            let mut nodes=detail.iter();
            ensure!(anchors.iter().all(|p|nodes.any(|q|q==p)),"polyline {} lost an anchor",way.id);
            way.points=detail.clone();
            restored.insert(&way.id);
        }
        ensure!(restored.len()==self.trail_alignments.len()+self.road_alignments.len(),"unregistered or duplicate alignment");
        let mut unique = HashSet::new();
        for witness in &self.independent_walks {
            let id = &witness.way;
            ensure!(unique.insert(id), "duplicate pedestrian survey {id}");
            let way = src.ways.iter().find(|w| &w.id == id)
                .ok_or_else(|| anyhow::anyhow!("unknown pedestrian way {id}"))?;
            ensure!(witness.points.len() >= 2 && way.points == witness.points
                && matches!(way.highway.as_str(), "footway" | "path")
                && !way.bridge && !way.tunnel && !way.stairway && way.layer == 0
                && self.ways.get(id).is_some_and(|tags| {
                    tags.get("highway") == Some(&way.highway)
                    && match tags.get("footway").map(String::as_str) {
                        None => witness.sidewalk_host.is_none(),
                        Some("sidewalk") => self.separate_sidewalk(src, witness),
                        _ => false,
                    }
                    && tags.get("surface") == way.surface.as_ref()
                }), "detached or duplicated walking route {id}");
        }
        src.independent_walk_ids = self.independent_walks.iter()
            .map(|w| w.way.clone()).collect();
        Ok(())
    }

    pub fn apply(&self,src:&mut SourceNetwork) {
        for node in &self.osm {
            if node.tags.get("highway").is_some_and(|s|s=="stop")
                && node.tags.get("stop").is_some_and(|s|s=="all") && !node.id.is_empty() {
                for sign in &mut src.stops {
                    if sign.kind==eo_streetscape::ingest::ControlNodeKind::Stop
                        && dist(sign.pos,node.point)<0.02 {
                        sign.all_way=true;
                    }
                }
            }
            if node.tags.get("highway").is_some_and(|s|s=="crossing")
                && !src.crossings.iter().any(|&p| dist(p,node.point)<0.02) {
                src.crossings.push(node.point);
            }
        }
        // A mapped lack of lane dividers is independent of the number of travel
        // lanes. Keep turn arrows, crossings, bike symbols and the traffic graph.
        let mut unmarked: HashSet<_> = src.unmarked_way_ids.drain(..).collect();
        for way in &src.ways {
            let Some(tags) = self.ways.get(&way.id) else { continue };
            if tags.get("highway") == Some(&way.highway)
                && tags.get("lane_markings").is_some_and(|v| v == "no")
            {
                unmarked.insert(way.id.clone());
            }
        }
        src.unmarked_way_ids = unmarked.into_iter().collect();
        src.unmarked_way_ids.sort();
        src.curb_profiles = self.curb_profiles.clone();
        src.junction_surveys = self.junction_surveys.clone();
        for w in &mut src.ways {
            if let Some(tags)=self.ways.get(&w.id) {
                // Join per-lane restrictions to the surveyed street geometry.
                // Preserve the municipal widths and directional arrangement.
                let mut raw=w.clone();
                raw.apply_osm_tags(tags);
                // The path's explicit finish is independent of the road's lane and kerb model.
                if matches!(w.highway.as_str(), "path" | "footway" | "pedestrian") && tags.contains_key("surface") {
                    w.surface = raw.surface;
                    w.smoothness = raw.smoothness;
                }
                if tags.contains_key("turn:lanes") || tags.contains_key("turn:lanes:forward") ||
                    tags.contains_key("turn:lanes:backward") || raw.bus_lane {
                    w.turn_lanes_forward=raw.turn_lanes_forward;
                    w.turn_lanes_backward=raw.turn_lanes_backward;
                    w.bus_lane=raw.bus_lane;
                    w.transit_counts=raw.transit_counts;
                }
                // The city source keeps the total from the traffic table but loses its split.
                // Restore directional evidence without changing a surveyed through-lane count.
                if w.oneway == SourceOneway::Both && w.lanes_forward.is_none()
                    && w.lanes_backward.is_none() && (tags.contains_key("lanes:forward")
                    || tags.contains_key("lanes:backward")) {
                    let measured = eo_data::way_traffic::WayTraffic::active()
                        .and_then(|table| table.way(&w.id)).and_then(|row| row.split());
                    if let Some((forward, backward)) = measured {
                        w.lanes_forward = Some(forward);
                        w.lanes_backward = Some(backward);
                    } else {
                        w.lanes_forward = raw.lanes_forward;
                        w.lanes_backward = raw.lanes_backward;
                        if tags.contains_key("lanes") {
                            w.lanes = raw.lanes;
                        }
                    }
                }
                // A separate sidewalk is represented by its mapped path. Only explicit
                // absence should suppress a new sidewalk on the corresponding side.
                if raw.sidewalk_left_m == Some(0.0) { w.sidewalk_left_m = Some(0.0); }
                if raw.sidewalk_right_m == Some(0.0) { w.sidewalk_right_m = Some(0.0); }

                let side_tag = |key: &str| tags.get(key).or_else(|| tags.get("cycleway:both"))
                    .or_else(|| tags.get("cycleway")).map(String::as_str);
                if w.bike_left && raw.bike_two_way_left { w.bike_two_way_left=true; }
                if w.bike_right && raw.bike_two_way_right { w.bike_two_way_right=true; }
                let shared = |tag| matches!(tag, Some("shared_lane" | "share_busway"));
                let measured_right = self.bike_observations.get(&w.id)
                    .is_some_and(|entry| entry.supports_right_lane(w));
                let measured = w.provenance == eo_streetscape::ingest::ProvenanceKind::Survey;
                if side_tag("cycleway:left") == Some("no")
                    || (shared(side_tag("cycleway:left")) && !measured) {
                    w.bike_left = false;
                    w.bike_sep_left = BikeSeparationKind::None;
                    w.bike_two_way_left = false;
                }
                if side_tag("cycleway:right") == Some("no")
                    || (shared(side_tag("cycleway:right")) && !measured && !measured_right) {
                    w.bike_right = false;
                    w.bike_sep_right = BikeSeparationKind::None;
                    w.bike_two_way_right = false;
                }
                if !w.bike_left && !w.bike_right { w.bike_separated = false; }
                // An access restriction and a positive bus designation apply to
                // the entire link, including a single lane without bus:lanes tags.
                if tags.get("access").is_some_and(|v| v == "no")
                    && tags.get("bus").is_some_and(|v| v == "designated")
                    && w.oneway != SourceOneway::Both {
                    let count = w.lanes.unwrap_or(1);
                    let reverse = w.oneway == SourceOneway::Reverse;
                    w.bus_lane = true;
                    w.transit_counts[usize::from(reverse)] = count;
                    let roles = if reverse { &mut w.turn_lanes_backward } else { &mut w.turn_lanes_forward };
                    *roles = vec![LaneRoleHint::BusOnly; count as usize];
                }

            }
        }
        let ids:HashSet<_>=self.rails.iter().map(|r|r.id.as_str()).collect();
        src.rail_tracks.retain(|r|!ids.contains(r.id.trim_start_matches("osm-")));
        for r in &self.rails {
            let railway=match r.tags.get("railway").map(String::as_str){
                Some("tram")=>RailwayKind::Tram,
                Some("light_rail")=>RailwayKind::LightRail,
                Some("rail"|"subway"|"narrow_gauge")=>RailwayKind::HeavyRail,
                _=>continue,
            };
            let gauge_m=r.tags.get("gauge").and_then(|t|t.split(';').next()?.parse::<f64>().ok()).map(|mm|mm*0.001);
            src.rail_tracks.push(SourceRailTrack{id:r.id.clone(),railway,points:r.points.clone(),level_id:r.level,gauge_m});
        }
        for stop in &self.gtfs {
            if self.is_surface(stop) && stop.routes.iter().any(|(_,m)|matches!(m.as_str(),"3"|"11")) {
                src.bus_stops.push(SourceBusStop{id:format!("gtfs-{}",stop.id),pos:stop.point,length_m:None});
            }
        }
        for n in &self.osm {
            if n.tags.get("emergency").is_some_and(|s|s=="fire_hydrant")
                && !src.hydrants.iter().any(|&p|dist(p,n.point)<1.0) {
                src.hydrants.push(n.point);
            }
        }
    }
}

#[cfg(test)]
mod source_tests {
    use super::*;
    use eo_streetscape::ingest::GlobalFrame;

    #[test]
    fn marked_direction_does_not_invent_a_divider() {
        let mut src = SourceNetwork::empty("junction", "test", GlobalFrame::at_lat_lon(0.,0.,1.));
        let mut obs = Observations::default();
        for (id, divider) in [("a", "no"), ("b", "yes"), ("c", "")] {
            let mut road=SourceWay::simple(id, id, "secondary", vec![[0.,0.],[60.,0.]]);
            road.lanes=Some(2);
            road.oneway=SourceOneway::Forward;
            obs.ways.insert(id.into(), HashMap::from([("highway".into(),"secondary".into()),
                ("lane_markings".into(),divider.into())]));
            src.ways.push(road);
        }
        obs.apply(&mut src);
        obs.apply(&mut src);
        assert_eq!(src.unmarked_way_ids, vec!["a"]);
        assert!(src.ways.iter().all(|w| w.lanes == Some(2) && w.oneway == SourceOneway::Forward));
    }

    #[test]
    fn independent_sidewalk_needs_an_absent_matching_road_side() {
        let mut src = SourceNetwork::empty("junction", "test", GlobalFrame::at_lat_lon(0.,0.,1.));
        let mut obs = Observations::default();
        let mut road=SourceWay::simple("r", "r", "secondary", vec![[0.,0.],[60.,0.]]);
        road.sidewalk_right_m=Some(0.);
        src.ways.push(road);
        obs.ways.insert("r".into(), HashMap::from([("highway".into(),"secondary".into()),
            ("sidewalk".into(),"left".into())]));
        let mut w = IndependentWalk{way:"p".into(),points:vec![[0.,6.],[60.,6.]],sidewalk_host:Some("r".into())};
        assert!(obs.separate_sidewalk(&src,&w));
        w.points.reverse();
        assert!(obs.separate_sidewalk(&src,&w));
        w.points=vec![[0.,-6.],[60.,-6.]];
        assert!(!obs.separate_sidewalk(&src,&w));
        w.points=vec![[30.,3.],[30.,12.]];
        assert!(!obs.separate_sidewalk(&src,&w));
        w.points=vec![[0.,6.],[60.,6.]];
        src.ways[0].sidewalk_right_m=Some(1.8);
        assert!(!obs.separate_sidewalk(&src,&w));
    }

    fn apply(tags: &[(&str, &str)], evidence: Option<ObservedBikeway>) -> SourceWay {
        let mut source = SourceNetwork::empty("test", "test", GlobalFrame::at_lat_lon(0., 0., 1.));
        let mut road = SourceWay::simple("test", "test", "secondary_link", vec![[0., 0.], [-50., 0.]]);
        road.lanes = Some(3);
        let mut observations = Observations::default();
        let tags: HashMap<_, _> = tags.iter()
            .map(|(key, value)| (key.to_string(), value.to_string())).collect();
        road.oneway = if tags.get("oneway").is_some_and(|value| value == "yes") {
            SourceOneway::Forward
        } else {
            SourceOneway::Both
        };
        road.bike_right = true;
        road.bike_sep_right = BikeSeparationKind::Painted;
        observations.ways.insert(road.id.clone(), tags);
        if let Some(evidence) = evidence {
            observations.bike_observations.insert(road.id.clone(), evidence);
        }
        source.ways.push(road);
        observations.apply(&mut source);
        source.ways.pop().unwrap()
    }

    #[test]
    fn pedestrian_curve_requires_matching_highway_surface_and_anchors() {
        let mut source=SourceNetwork::empty("test","test",GlobalFrame::at_lat_lon(0.,0.,1.));
        let path=SourceWay::simple("f","","footway",vec![[0.,0.],[5.,0.],[10.,0.]]);
        source.ways.push(path);
        let mut obs=Observations::default();
        let detail=vec![[0.,0.],[2.,1.],[5.,0.],[10.,0.]];
        obs.trail_alignments.insert("f".into(),detail.clone());
        assert!(obs.restore_paths(&mut source.clone()).is_err());
        obs.ways.insert("f".into(),HashMap::from([("highway".to_owned(),"footway".to_owned())]));
        let mut plain=source.clone();
        obs.restore_paths(&mut plain).unwrap();
        assert_eq!(plain.ways[0].points,detail);
        assert_eq!(plain.ways[0].surface,None);
        source.ways[0].surface=Some("concrete".into());
        assert!(obs.restore_paths(&mut source.clone()).is_err());
        obs.ways.get_mut("f").unwrap().insert("surface".into(),"concrete".into());
        obs.restore_paths(&mut source).unwrap();
        assert_eq!(source.ways[0].points,detail);
        assert_eq!(source.ways[0].surface.as_deref(),Some("concrete"));
    }

    #[test]
    fn independent_walk_needs_exact_geometry_and_compatible_tags() {
        let mut src = SourceNetwork::empty("test","test", GlobalFrame::at_lat_lon(0.,0.,1.));
        let points = vec![[4.,0.],[5.,5.],[4.,8.]];
        src.ways.push(SourceWay::simple("p","","path",points.clone()));
        let mut obs = Observations::default();
        obs.ways.insert("p".into(),HashMap::from([("highway".into(),"path".into())]));
        obs.independent_walks.push(IndependentWalk{way:"p".into(),points,sidewalk_host:None});
        obs.restore_paths(&mut src).unwrap();
        assert_eq!(src.independent_walk_ids,["p"]);
        obs.ways.get_mut("p").unwrap().insert("footway".into(),"sidewalk".into());
        assert!(obs.restore_paths(&mut src).is_err());
        obs.ways.get_mut("p").unwrap().remove("footway");
        obs.independent_walks[0].points[1][0] += 1.;
        assert!(obs.restore_paths(&mut src).is_err());
    }

    #[test]
    fn motor_bend_keeps_its_intersections_and_lane_tags() {
        let mut source = SourceNetwork::empty("test","test", GlobalFrame::at_lat_lon(0.,0.,1.));
        let mut road = SourceWay::simple("r","Bend","secondary_link",vec![[0.,0.],[8.,2.],[16.,0.]]);
        road.lanes = Some(2);
        road.oneway = SourceOneway::Forward;
        source.ways.push(road);
        let mut obs = Observations::default();
        obs.ways.insert("r".into(), HashMap::from([("highway".to_owned(), "secondary_link".to_owned())]));
        let curve=vec![[0.,0.],[4.,1.4],[8.,2.],[12.,1.4],[16.,0.]];
        obs.road_alignments.insert("r".into(),curve.clone());
        for bad in [
            vec![[0.,0.],[8.,2.2],[12.,1.4],[16.,0.]],
            vec![[0.,0.],[8.,2.],[8.,2.],[16.,0.]],
            curve.iter().copied().rev().collect(),
        ] {
            let original=obs.road_alignments.insert("r".into(),bad).unwrap();
            assert!(obs.restore_paths(&mut source.clone()).is_err());
            obs.road_alignments.insert("r".into(),original);
        }
        obs.restore_paths(&mut source).unwrap();
        let r=&source.ways[0];
        assert_eq!(r.points,curve);
        assert_eq!(r.lanes,Some(2));
        assert_eq!(r.oneway,SourceOneway::Forward);
    }

    #[test]
    fn restores_split_and_only_explicitly_absent_sidewalk() {
        let road = apply(&[
            ("lanes", "3"), ("lanes:forward", "2"), ("lanes:backward", "1"),
            ("sidewalk:left", "no"), ("sidewalk:right", "separate"),
        ], None);
        assert_eq!((road.lanes_forward, road.lanes_backward), (Some(2), Some(1)));
        assert_eq!((road.sidewalk_left_m, road.sidewalk_right_m), (Some(0.), None));
    }

    #[test]
    fn bus_only_without_lane_tags() {
        let road = apply(&[
            ("oneway", "yes"), ("access", "no"), ("bus", "designated"), ("cycleway:right", "no"),
        ], None);
        assert!(!road.bike_right);
        assert_eq!(road.turn_lanes_forward, vec![LaneRoleHint::BusOnly; 3]);
        assert_eq!(road.transit_counts, [3, 0]);
    }

    #[test]
    fn shared_lane_requires_matching_survey_direction_and_alignment() {
        let tags = &[("oneway", "yes"), ("cycleway:right", "shared_lane")];
        let survey = |dir: &str, x: f64, y: f64| ObservedBikeway {
            cnn: 1, class: 2, dir: dir.into(), line: vec![[0., 2.], [x, y]],
        };
        assert!(!apply(tags, None).bike_right);
        assert!(apply(tags, Some(survey("W", -50., 2.))).bike_right);
        assert!(!apply(tags, Some(survey("E", -50., 2.))).bike_right);
        assert!(!apply(tags, Some(survey("W", -50., 15.))).bike_right);
    }
}
