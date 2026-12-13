//! PR1 check for `--ped-posts-from-signals`: the walk's boxed `pedSignalPost` items against the
//! pedestrian heads the signal plan (`signals.rs`) puts on every signalised junction.
//!
//!   cargo run --release -p eo-props --example ped_posts -- [--at LAT,LON,RADIUS_M] [--json out.json]
//!
//! For every signalised node: the pedestrian heads the signal plan seats (`Model::PedHead`).
//! For every ribbon with a point inside the disc (default the Ferry Building corridor, 300 m
//! round 37.7952, -122.3940; `--at 0,0,0` for the whole city): the walk's `pedSignalPost` items,
//! each with its distance to the nearest signalised node and that node's pedestrian heads. A
//! walk post at a node with no planned pedestrian head would be the junction's only one: the
//! count of those is the switch's loss, reported, not hidden.
use eo_props::Model;
use std::collections::HashMap;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let at: Vec<f64> = opt("--at").unwrap_or_else(|| "37.7952,-122.3940,300".into()).split(',').map(|s| s.parse().unwrap()).collect();
    eo_props::props_v2::set_street_props_v2(true);
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let geo = eo_data::geo::GeoFrame::of_city(&city.meta);
    let whole = at[2] <= 0.0;
    let c = geo.plan_xz(at[0], at[1]);
    let r2 = at[2] * at[2];
    let near = |x: f64, z: f64| whole || (x - c[0]).powi(2) + (z - c[1]).powi(2) <= r2;
    let w = eo_props::load_world(&paths).unwrap();
    w.install_furniture(&city.buildings).unwrap();
    let plan = &w.street.plan;
    // the signal plan's pedestrian heads per signalised node
    let mut heads: HashMap<usize, usize> = HashMap::new();
    let mut sig_nodes = vec![];
    for (ni, n) in plan.nodes.iter().enumerate() {
        if !n.signalised() {
            continue;
        }
        let (mut props, mut fittings) = (vec![], vec![]);
        eo_props::signals::plan_node_with(&w, ni, &mut props, &mut fittings);
        heads.insert(ni, props.iter().filter(|p| p.model == Model::PedHead).count());
        sig_nodes.push(ni);
    }
    let in_disc: Vec<usize> = sig_nodes.iter().copied().filter(|&ni| near(plan.nodes[ni].position[0], plan.nodes[ni].position[1])).collect();
    let no_heads_city = sig_nodes.iter().filter(|ni| heads[ni] == 0).count();
    let no_heads_disc = in_disc.iter().filter(|ni| heads[ni] == 0).count();
    // the walk's pedSignalPost items on the ribbons inside the disc
    let f = w.furniture().clone();
    let mut posts = vec![];
    for (ei, e) in plan.entries.iter().enumerate() {
        if !e.points.iter().any(|p| near(p[0], p[1])) {
            continue;
        }
        let fe = f.entry(&w, ei);
        for it in &fe.items {
            if f.kind_id(it.kind) != "pedSignalPost" || !near(it.x, it.z) {
                continue;
            }
            let (ni, d) = sig_nodes
                .iter()
                .map(|&ni| (ni, ((plan.nodes[ni].position[0] - it.x).powi(2) + (plan.nodes[ni].position[1] - it.z).powi(2)).sqrt()))
                .fold((usize::MAX, f64::MAX), |a, b| if b.1 < a.1 { b } else { a });
            let ll = geo.lat_lon(it.x, it.z);
            posts.push(serde_json::json!({
                "x": it.x, "z": it.z, "lat": ll.0, "lon": ll.1, "yaw": it.rotation,
                "phase": it.phase.name(), "surveyed": it.surveyed,
                "nearest_signal_node": ni, "node_distance_m": d, "node_ped_heads": heads.get(&ni).copied().unwrap_or(0),
            }));
        }
    }
    let lone = posts.iter().filter(|p| p["node_ped_heads"] == 0).count();
    let out = serde_json::json!({
        "what": "walk pedSignalPost items vs the signal plan's pedestrian heads (eo-props examples/ped_posts.rs)",
        "disc": { "lat": at[0], "lon": at[1], "radius_m": at[2], "whole_city": whole },
        "signal_nodes_city": sig_nodes.len(),
        "signal_nodes_without_ped_heads_city": no_heads_city,
        "ped_heads_city": heads.values().sum::<usize>(),
        "signal_nodes_disc": in_disc.len(),
        "signal_nodes_without_ped_heads_disc": no_heads_disc,
        "ped_heads_disc": in_disc.iter().map(|ni| heads[ni]).sum::<usize>(),
        "walk_ped_posts_disc": posts.len(),
        "walk_ped_posts_at_nodes_without_ped_heads": lone,
        "walk_ped_posts": posts,
    });
    let text = serde_json::to_string_pretty(&out).unwrap();
    if let Some(p) = opt("--json") {
        std::fs::write(&p, &text).unwrap();
    }
    let mut head = out.clone();
    head.as_object_mut().unwrap().remove("walk_ped_posts");
    println!("{}", serde_json::to_string_pretty(&head).unwrap());
}
