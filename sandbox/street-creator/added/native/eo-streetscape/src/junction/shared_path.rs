//! An axial, same-pavement continuation from a mixed street to a cycle path
//! uses both mouths. Detached paths joining a street edge still stop at the walk.
use crate::{
    geom2d::{dist, dot},
    network::{CleanedNetwork, JunctionCluster, JunctionKind},
};

pub(super) fn connected(net: &CleanedNetwork, joint: &JunctionCluster) -> bool {
    let [a, b] = joint.legs.as_slice() else {
        return false;
    };
    if joint.kind != JunctionKind::ThroughJoint
        || joint.signalized
        || joint.level_id != 0
        || dot(a.out_dir, b.out_dir) > -15_f64.to_radians().cos()
    {
        return false;
    }
    let x = &net.corridors[a.corridor_idx];
    let y = &net.corridors[b.corridor_idx];
    if !matches!(
        (x.highway.as_str(), y.highway.as_str()),
        ("unclassified", "cycleway") | ("cycleway", "unclassified")
    ) || x.name.is_empty()
        || x.name != y.name
    {
        return false;
    }
    [a, b].into_iter().all(|leg| {
        let c = &net.corridors[leg.corridor_idx];
        let end = if leg.at_start {
            c.points.first()
        } else {
            c.points.last()
        };
        c.level_id == joint.level_id
            && c.surface.as_deref() == Some("asphalt")
            && !c.noexit
            && !c.roundabout
            && c.source_way_ids.len() == 1
            && end.is_some_and(|p| dist(*p, joint.center) <= 0.001)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ingest::{GlobalFrame, SourceNetwork, SourceWay},
        network::clean_network,
    };
    use eo_data::standards::Rulebook;

    #[test]
    fn opposed_shared_node_keeps_cycle_mouth_but_detached_paths_do_not() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let mut src = SourceNetwork::empty("paths", rb.id(), GlobalFrame::at_lat_lon(0., 0., 1.));
        for (id, kind, points) in [
            ("road", "unclassified", vec![[-20., 0.], [0., 0.]]),
            ("path", "cycleway", vec![[0., 0.], [24., 0.2], [100., 8.]]),
        ] {
            let mut w = SourceWay::simple(id, "Lakeside", kind, points);
            w.surface = Some("asphalt".into());
            w.lanes = Some(if kind == "cycleway" { 1 } else { 2 });
            src.ways.push(w);
        }
        let mut net = clean_network(&src, &rb).unwrap();
        let idx = net.clusters.iter().position(|c| c.legs.len() == 2).unwrap();
        let joint = net.clusters[idx].clone();
        assert!(connected(&net, &joint));
        let mut bend = joint.clone();
        bend.legs[0].out_dir = [-0.985, 0.172];
        bend.legs[1].out_dir = [1., 0.];
        assert!(connected(&net, &bend));
        let mut off_axis = joint.clone();
        off_axis.legs[0].out_dir = [0., 1.];
        assert!(!connected(&net, &off_axis));
        let mut detached = joint.clone();
        detached.center[0] += 0.02;
        assert!(!connected(&net, &detached));
        let path = net
            .corridors
            .iter_mut()
            .find(|c| c.highway == "cycleway")
            .unwrap();
        path.highway = "footway".into();
        assert!(!connected(&net, &joint));
    }
}
