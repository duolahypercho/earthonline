//! Optional point restrictions extracted from the pinned OSM archive.
//! Existing source rules and the ordinary contract builder remain authoritative.
use anyhow::{ensure, Context, Result};
use eo_streetscape::{
    contract::TurnMovement,
    ingest::{SourceNetwork, SourceTurnRestriction},
    section::StripKind,
    network::CleanedNetwork,
    contract::StreetContract,
};
use serde::Deserialize;
use std::{collections::{BTreeMap, BTreeSet}, path::Path};

#[derive(Deserialize)]
struct Archive {
    sha256: String,
}

#[derive(Deserialize)]
pub(super) struct Policy {
    schema_version: u8,
    osm: Archive,
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    status: String,
    relation_id: String,
    tags: BTreeMap<String, String>,
    members: Vec<(String, String, String)>,
    restriction: Option<SourceTurnRestriction>,
    junction_id: Option<u64>,
    from_corridor_id: Option<u64>,
    to_corridor_id: Option<u64>,
    target_arc_ids: Option<BTreeSet<u64>>,
    blocked_arc_ids: Option<BTreeSet<u64>>,
}

fn movement(value: &str) -> Result<(bool, TurnMovement)> {
    let (mode, turn) = value.split_once('_').context("invalid OSM restriction")?;
    ensure!(matches!(mode, "only" | "no"), "unsupported OSM restriction mode");
    let turn = match turn {
        "left_turn" => TurnMovement::Left,
        "right_turn" => TurnMovement::Right,
        "straight_on" => TurnMovement::Through,
        "u_turn" => TurnMovement::UTurn,
        _ => anyhow::bail!("unknown OSM maneuver {turn}"),
    };
    Ok((mode == "only", turn))
}

impl Entry {
    fn restriction(&self) -> Result<&SourceTurnRestriction> {
        self.restriction.as_ref().context("missing OSM turn restriction")
    }

    fn check(&self, src: &SourceNetwork) -> Result<()> {
        let r = self.restriction()?;
        ensure!(
            !self.relation_id.is_empty() && self.relation_id.bytes().all(|b| b.is_ascii_digit())
                && r.id == format!("osm-turn:{}", self.relation_id)
                && self.tags.get("type").map(String::as_str) == Some("restriction")
                && !self.tags.keys().any(|k| k == "except" || k.starts_with("restriction:")
                    || k.ends_with(":conditional"))
                && r.only == movement(self.tags.get("restriction").context("missing rule")?)?.0,
            "unsupported OSM restriction {}", r.id
        );
        let members = [
            ("way", r.from_way.clone(), "from"),
            ("node", r.via_id.to_string(), "via"),
            ("way", r.to_way.clone(), "to"),
        ];
        ensure!(
            r.from_way != r.to_way && self.members.len() == 3 &&
                members.iter().all(|(t, n, k)| self.members.iter().any(
                    |(a, b, c)| a == t && b == n && c == k)),
            "OSM membership changed for {}", r.id
        );
        for id in [&r.from_way, &r.to_way] {
            let way = src.ways.iter().find(|w| w.id == *id).context("missing OSM member way")?;
            ensure!(
                [way.points.first(), way.points.last()].into_iter().flatten().filter(|p|
                    (p[0] - r.pos[0]).hypot(p[1] - r.pos[1]) <= 0.10).count() == 1,
                "OSM via is no longer an endpoint for {}", r.id
            );
        }
        ensure!(
            src.turn_restrictions.iter().all(|t| t.id != r.id &&
                (t.from_way != r.from_way || t.via_id != r.via_id || t.to_way != r.to_way)),
            "duplicate turn restriction {}", r.id
        );
        Ok(())
    }

    fn verify(&self, net: &CleanedNetwork, contract: &StreetContract) -> Result<()> {
        let r = self.restriction()?;
        let junction = self.junction_id.context("missing junction")?;
        let from = self.from_corridor_id.context("missing from corridor")?;
        let to = self.to_corridor_id.context("missing to corridor")?;
        let expected = movement(self.tags.get("restriction").context("missing rule")?)?.1;
        let graph = &contract.traffic_graph;
        let mut matches = 0;
        for cluster in &net.clusters {
            if (cluster.center[0] - r.pos[0]).hypot(cluster.center[1] - r.pos[1]) > 28.0 {
                continue;
            }
            let mut a = Vec::new();
            let mut b = Vec::new();
            for leg in &cluster.legs {
                let corridor = &net.corridors[leg.corridor_idx];
                if corridor.source_way_ids.contains(&r.from_way) { a.push(corridor); }
                if corridor.source_way_ids.contains(&r.to_way) { b.push(corridor); }
            }
            if a.is_empty() || (!r.only && b.is_empty()) { continue; }
            ensure!(
                cluster.id == junction && a.len() == 1 && b.len() == 1 && from != to
                    && a[0].id == from && b[0].id == to
                    && a[0].source_way_ids.len() == 1 && b[0].source_way_ids.len() == 1
                    && (cluster.center[0] - r.pos[0]).hypot(cluster.center[1] - r.pos[1]) <= 0.10,
                "OSM rule would reach a different or merged arm for {}", r.id
            );
            matches += 1;
        }
        ensure!(matches == 1, "missing or ambiguous junction for {}", r.id);
        let mut target = BTreeSet::new();
        let mut blocked = BTreeSet::new();
        for arc in graph.turn_arcs.iter().filter(|a| a.junction_id == junction) {
            let enter = graph.lanes.iter().find(|l| l.id == arc.from_lane_id).context("missing approach")?;
            if enter.corridor_id != from { continue; }
            let leave = graph.lanes.iter().find(|l| l.id == arc.to_lane_id).context("missing exit")?;
            let direct = leave.corridor_id == to;
            if direct {
                ensure!(arc.movement == expected, "stale maneuver for {}", r.id);
                target.insert(arc.id);
            }
            if direct == r.only { continue; }
            ensure!(
                !arc.legal && !matches!(enter.kind, StripKind::BikeOnly | StripKind::Tramway)
                    && !matches!(leave.kind, StripKind::BikeOnly | StripKind::Tramway)
                    && !graph.service_movements.iter().any(|s| s.arc_id == arc.id),
                "OSM turn still open or conflicts with another mode for {}", r.id
            );
            blocked.insert(arc.id);
        }
        ensure!(
            !target.is_empty() && !blocked.is_empty()
                && self.target_arc_ids.as_ref() == Some(&target)
                && self.blocked_arc_ids.as_ref() == Some(&blocked),
            "OSM turn arc membership changed for {}", r.id
        );
        for plan in &contract.signal_plans {
            for phase in &plan.phases {
                ensure!(!phase.vehicle_movements.iter().chain(&phase.protected_turns)
                    .chain(&phase.permissive_turns).any(|id| blocked.contains(id)),
                    "OSM restriction remains in a signal phase for {}", r.id);
            }
        }
        Ok(())
    }
}

impl Policy {
    pub(super) fn read(path: &Path) -> Result<Self> {
        let mut data: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(data.schema_version == 1 && data.osm.sha256.len() == 64
            && data.osm.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "invalid OSM restriction source");
        ensure!(data.entries.iter().all(|e| matches!(e.status.as_str(), "apply" | "review" | "registered")),
            "unknown OSM restriction status");
        data.entries.retain(|e| e.status == "apply");
        Ok(data)
    }

    pub(super) fn install(&self, src: &mut SourceNetwork) -> Result<()> {
        for entry in &self.entries {
            entry.check(src)?;
            src.turn_restrictions.push(entry.restriction()?.clone());
        }
        Ok(())
    }

    pub(super) fn verify(&self, net: &CleanedNetwork, contract: &StreetContract) -> Result<()> {
        for entry in &self.entries { entry.verify(net, contract)?; }
        Ok(())
    }
}
