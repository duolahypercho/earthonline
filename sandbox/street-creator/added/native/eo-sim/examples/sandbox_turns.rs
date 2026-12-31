//! CPU-only regression for the distinction between a legal movement and one
//! the current controller can actually steer. Read fixtures from this sandbox.
use anyhow::{Context, Result, ensure};
use eo_sim::{
    Network, SignalTiming, Standards, StreetDims,
    contract::{StreetContract, TurnMovement},
    geom::{Movement, PlanKind},
    routing::find_lane_route,
};
use std::path::{Path, PathBuf};

fn read(path: &Path) -> Result<StreetContract> {
    serde_json::from_slice(&std::fs::read(path)?)
        .with_context(|| format!("reading {}", path.display()))
}

fn check(path: &Path, expected: &[u64]) -> Result<()> {
    let standard = Standards::parse(include_bytes!(
        "../../../scripts/world-data/sources/california-street-standards.json"
    ))?;
    let dims = StreetDims::from_standards(&standard)?;
    let mut net = Network::new(SignalTiming::from_standards(&standard)?);
    let contract = read(path)?;
    let map = net.add_contract(&contract, &dims);
    for id in expected {
        let arc = contract
            .traffic_graph
            .turn_arcs
            .iter()
            .find(|a| a.id == *id)
            .context("missing measured turn")?;
        ensure!(
            arc.legal && arc.movement == TurnMovement::UTurn,
            "missing source permission {id}"
        );
        let from = map[&arc.from_lane_id];
        let to = map[&arc.to_lane_id];
        let lane = &net.lanes[from as usize];
        let idx = lane
            .links
            .iter()
            .position(|l| l.to == to)
            .with_context(|| format!("missing runtime link {id}"))?;
        let link = &lane.links[idx];
        let plan = link.plan.as_ref().context("no turn plan")?;
        println!(
            "turn {id}, legal {}, drivable {}, kind {:?}, angle {:.4}°, radius {:.4}",
            link.legal,
            link.drivable,
            plan.kind,
            plan.theta.abs().to_degrees(),
            plan.radius
        );
        ensure!(
            link.legal && link.movement == Movement::UTurn,
            "changed source rule {id}"
        );
        ensure!(
            plan.kind == PlanKind::Line && !plan.drivable() && !link.drivable,
            "planner admitted sharp reversal {id}"
        );
        ensure!(
            !net.link_reachable(from, idx, 0.) && net.plan_from_arc(from, idx, 0.).is_none(),
            "unfit turn reachable {id}"
        );
        if let Some(route) = find_lane_route(&net, from, 0., to, 0., 4.85, 1.84, 1024) {
            ensure!(
                route
                    .steps
                    .iter()
                    .all(|s| s.lane != from || s.next_link as usize != idx),
                "route selected unfit turn {id}"
            );
        }
        for other in lane.links.iter().filter(|l| l.to != to) {
            println!(
                "alternative {:?} legal {}, drivable {}, plan {:?}",
                other.movement,
                other.legal,
                other.drivable,
                other
                    .plan
                    .as_ref()
                    .map(|p| (p.kind, p.theta.to_degrees(), p.radius))
            );
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../check");
    let configured = std::env::var("EO_TURN_LABEL").ok();
    check(
        &root
            .join(configured.as_deref().unwrap_or("armReady"))
            .join("place_03/contract.json"),
        &[7382737663179234845, 12190034146412972811],
    )?;
    check(
        &root
            .join(configured.as_deref().unwrap_or("joinedFronts"))
            .join("place_05/contract.json"),
        &[515467836222444906],
    )?;
    Ok(())
}

fn main() -> Result<()> {
    run()
}

#[test]
fn unfit_reversals_are_not_departure_choices() -> Result<()> {
    run()
}

#[derive(serde::Deserialize)]
struct Surface {
    triangles: Vec<[[f32; 3]; 3]>,
    profile: Profile,
}

#[derive(serde::Deserialize)]
struct Profile {
    body: [f64; 3],
    wheels: [f64; 5],
    wheelbase_m: f64,
    max_steer_rad: f64,
}

#[test]
fn measured_fallback_keeps_source_controls_and_limits() -> Result<()> {
    use eo_sim::network::MeasuredTurns;
    use std::sync::Arc;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let label = std::env::var("EO_TURN_LABEL").unwrap_or_else(|_| "armBound".into());
    let contract = read(&root.join(format!("check/{label}/place_03/contract.json")))?;
    let prefix = root.join(format!("logs/route-crosscheck-measured-{label}-03"));
    let fixture: Surface = serde_json::from_slice(&std::fs::read(prefix.with_extension("json"))?)?;
    let p = &fixture.profile;
    let pavement = |triangles: &[[[f32; 3]; 3]], lock| {
        MeasuredTurns::new(triangles, p.body, -p.wheels[2], p.wheelbase_m, lock)
            .map(Arc::new)
            .context("invalid drawn pavement")
    };
    let standard = Standards::parse(include_bytes!(
        "../../../scripts/world-data/sources/california-street-standards.json"
    ))?;
    let dims = StreetDims::from_standards(&standard)?;
    let new_network =
        || -> Result<Network> { Ok(Network::new(SignalTiming::from_standards(&standard)?)) };
    let mut ordinary = new_network()?;
    let old = ordinary.add_contract(&contract, &dims);
    let mut net = new_network()?;
    let map = net.add_contract_with_pavement(
        &contract,
        &dims,
        pavement(&fixture.triangles, p.max_steer_rad)?,
    );
    ensure!(old == map);
    let mut paths = vec![];
    for arc in &contract.traffic_graph.turn_arcs {
        let (Some(&from), Some(&to)) = (map.get(&arc.from_lane_id), map.get(&arc.to_lane_id))
        else {
            continue;
        };
        let lane = &net.lanes[from as usize];
        let prior = &ordinary.lanes[from as usize];
        ensure!(format!("{:?}", lane.control) == format!("{:?}", prior.control));
        let Some(idx) = lane.links.iter().position(|l| l.to == to) else {
            continue;
        };
        let before = &prior.links[idx];
        let link = &lane.links[idx];
        ensure!(
            link.to == before.to && link.legal == before.legal && link.movement == before.movement
        );
        ensure!(link.yields_to_crosswalks == before.yields_to_crosswalks);
        ensure!(link.yields_to_crossbikes == before.yields_to_crossbikes);
        ensure!(
            link.protected_arrow_only == before.protected_arrow_only
                && link.weight == before.weight
        );
        if before.drivable == link.drivable {
            ensure!(before.plan.as_ref().map(|p| p.kind) == link.plan.as_ref().map(|p| p.kind));
            continue;
        }
        ensure!(
            arc.legal
                && link.drivable
                && matches!(arc.movement, TurnMovement::Left | TurnMovement::Right)
        );
        let plan = link.plan.as_ref().context("no measured plan")?;
        ensure!(plan.kind == PlanKind::Merge && plan.drivable());
        ensure!(plan.radius >= p.wheelbase_m / p.max_steer_rad.tan());
        ensure!(link.fits_vehicle(4.85, 1.84) && !link.fits_vehicle(5.89, 2.03));
        ensure!(net.link_reachable(from, idx, 0.) && net.plan_from_arc(from, idx, 0.).is_some());
        let route =
            find_lane_route(&net, from, 0., to, 0., 4.85, 1.84, 1024).context("no route")?;
        ensure!(route.steps[0].next_link as usize == idx);
        if let Some(r) = find_lane_route(&net, from, 0., to, 0., 5.89, 2.03, 1024) {
            ensure!(r.steps[0].next_link as usize != idx);
        }
        let count = (plan.arc_len / 0.025).ceil() as usize;
        let poses: Vec<_> = (0..=count)
            .map(|i| plan.pose_at(plan.arc_len * i as f64 / count as f64))
            .collect();
        paths.push(serde_json::json!({"arc_id": arc.id, "poses": poses}));
        println!(
            "restored {} control {:?} radius {:.5}, yield {:?}",
            arc.id, lane.control, plan.radius, link.yields_to_crosswalks
        );
    }
    let mut relevant = 0;
    let mut missing = 0;
    for pair in &contract.traffic_graph.conflicts {
        if !paths
            .iter()
            .any(|r| r["arc_id"] == pair.arc_a || r["arc_id"] == pair.arc_b)
        {
            continue;
        }
        let lookup = |id| {
            let a = contract
                .traffic_graph
                .turn_arcs
                .iter()
                .find(|v| v.id == id)?;
            let from = *map.get(&a.from_lane_id)?;
            let to = *map.get(&a.to_lane_id)?;
            let lane = &net.lanes[from as usize];
            let idx = lane
                .links
                .iter()
                .position(|l| l.to == to && l.drivable && l.legal)?;
            Some((
                lane.end_node,
                net.movement_index(lane.end_node, from, idx as u16)?,
            ))
        };
        if let (Some((ap, ai)), Some((bp, bi))) = (lookup(pair.arc_a), lookup(pair.arc_b)) {
            relevant += 1;
            if !net.measured_claim_conflict((ap, ai), (bp, bi))
                || !net.measured_claim_conflict((bp, bi), (ap, ai))
            {
                missing += 1;
                println!(
                    "missed conflict {} {} at nodes {} {}",
                    pair.arc_a, pair.arc_b, ap, bp
                );
            }
        }
    }
    println!("registered conflicts {relevant}, missed {missing}");
    ensure!(relevant > 0 && missing == 0);
    let id = 5982022931244998611u64;
    ensure!(
        paths.iter().any(|r| r["arc_id"] == id),
        "no fit for the certified left"
    );
    let arc = contract
        .traffic_graph
        .turn_arcs
        .iter()
        .find(|a| a.id == id)
        .unwrap();
    let from = map[&arc.from_lane_id];
    let to = map[&arc.to_lane_id];
    ensure!(!net.lanes[from as usize].terminus);
    let mut elevated = fixture.triangles.clone();
    for vertex in elevated.iter_mut().flatten() {
        vertex[1] += 4.0;
    }
    let mut blocked = contract.clone();
    blocked
        .traffic_graph
        .turn_arcs
        .iter_mut()
        .find(|a| a.id == id)
        .unwrap()
        .legal = false;
    for (input, drawn) in [
        (&blocked, pavement(&fixture.triangles, p.max_steer_rad)?),
        (
            &contract,
            pavement(&fixture.triangles, p.max_steer_rad / 2.)?,
        ),
        (
            &contract,
            pavement(&fixture.triangles[..1], p.max_steer_rad)?,
        ),
        (&contract, pavement(&elevated, p.max_steer_rad)?),
    ] {
        let mut rejected = new_network()?;
        rejected.add_contract_with_pavement(input, &dims, drawn);
        ensure!(
            !rejected.lanes[from as usize]
                .links
                .iter()
                .any(|l| l.to == to && l.drivable)
        );
    }
    std::fs::write(
        prefix.with_extension("plans.json"),
        serde_json::to_vec(&paths)?,
    )?;
    Ok(())
}
