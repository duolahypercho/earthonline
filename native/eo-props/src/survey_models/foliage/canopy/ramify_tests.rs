use super::*;

/// A trunk with two limbs, and a cloud of shoots about them.
fn crown() -> (Vec<[i16; 5]>, Vec<Shoot>) {
    let nodes = vec![
        [-1, 0, 0, 0, 130],
        [0, 0, 3000, 0, 120],
        [1, 0, 5000, 0, 90],
        [2, 1200, 6500, 0, 25],
        [2, -900, 6900, 600, 22],
    ];
    let shoots = (0..400)
        .map(|i| {
            let [a, b, c, _] = variation(77, i);
            let (s, t) = (a * std::f32::consts::TAU).sin_cos();
            let out = [s * (0.4 + 1.9 * b.sqrt()), 0., t * (0.4 + 1.9 * b.sqrt())];
            let joint = add(out, [0., 5. + 3.4 * c, 0.]);
            Shoot { joint, tip: add(joint, mul(unit(add(out, [0., 0.6, 0.])), 0.4)) }
        })
        .collect();
    (nodes, shoots)
}

#[test]
fn full_crowns_hang_every_shoot_and_carry_it() {
    let (nodes, shoots) = crown();
    for most in [0, 20, 90] {
        let net = grow(&nodes, &shoots, 1., most).unwrap();
        assert_eq!(net.limbs.len(), shoots.len());
        let own = net.limbs.iter().filter(|l| l.is_none()).count();
        assert!(own <= most && (most == 0 || own == most), "{own} limbs of {most}");
        // one tree, parents first, no limb thicker than its bearer but the generator's own
        assert_eq!(net.nodes[0][0], -1);
        for (k, q) in net.nodes.iter().enumerate().skip(1) {
            assert!(q[0] >= 0 && (q[0] as usize) < k, "joint {k} before its bearer");
            assert!(q[4] <= net.nodes[q[0] as usize][4], "joint {k} is thicker than its bearer");
        }
        // the generator's joints all stand where they stood, none thinner
        for q in &nodes {
            let same = net.nodes.iter().find(|n| n[1..4] == q[1..4]).expect("a joint was lost");
            assert!(same[4] >= q[4]);
        }
        // every twig's foot is on the wood or on another shoot
        let point = |q: &[i16; 5]| mul(read(&q[1..]), 0.001);
        let mut worst = 0f32;
        let mut feet = Vec::new();
        for (i, l) in net.limbs.iter().enumerate() {
            let Some(l) = l else { continue };
            let on = |a, b| length(sub(nearest(a, b, l.root).0, l.root));
            let wood = net.nodes.iter().skip(1).map(|q| on(point(&net.nodes[q[0] as usize]), point(q))).fold(f32::MAX, f32::min);
            let other = net.limbs.iter().zip(&shoots).enumerate().filter(|(j, _)| *j != i).filter_map(|(_, (o, s))| {
                let o = o.as_ref()?;
                Some(on(o.root, o.bend).min(on(o.bend, s.joint)).min(on(s.joint, s.tip)))
            });
            worst = worst.max(other.fold(wood, f32::min));
            assert!(l.radius[0] >= l.radius[1] && l.radius[1] > 0.0005);
            feet.push(l.root);
        }
        assert!(worst < 0.003, "a twig's foot stands {worst} m off its bearer");
        // no fan: the most twigs that leave from within 2 cm of each other
        let fan = feet.iter().map(|a| feet.iter().filter(|b| length(sub(*a, **b)) < 0.02).count()).max().unwrap();
        assert!(fan <= 12, "{fan} twigs leave from one point");
        let bare = net.limbs.iter().zip(&shoots).filter_map(|(l, s)| l.as_ref().map(|l| length(sub(s.joint, l.root))));
        let bare: Vec<f32> = bare.collect();
        let mean = bare.iter().sum::<f32>() / bare.len() as f32;
        // straight to the nearest limb they would be 1.2 m
        assert!(mean < 0.45, "{mean} m of bare twig on average");
    }
}

#[test]
fn full_crowns_give_the_trunk_its_own_radius() {
    let (nodes, shoots) = crown();
    let net = grow(&nodes, &shoots, 1., 90).unwrap();
    // under the crown the listed diameter stands
    assert!(net.nodes.iter().filter(|n| n[2] < 4300).all(|n| nodes.contains(&[n[0].min(1), n[1], n[2], n[3], n[4]]) || nodes.iter().any(|q| q[1..] == n[1..])));
    // a limb is thickened towards what it carries
    let limb = |x: i16| net.nodes.iter().find(|n| n[1] == x).unwrap()[4];
    assert!(limb(1200) > 25 && limb(-900) > 22, "{} {}", limb(1200), limb(-900));
}
