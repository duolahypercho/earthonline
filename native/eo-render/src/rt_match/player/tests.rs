use super::*;
use crate::rt_match::{SKIN_MAX_VERTS, SKIN_REGION_WORDS, SKIN_TOTAL_WORDS, SkJobGpu, select};

pub(super) fn fixture() -> (SkinSources, SkinLayout, Vec<SkinCand>) {
    let mut src = SkinSources::default();
    src.player = Some(Source { model: 5, center: [0., 1., 0.], meshes: [0, 1], palette: 72, joints: 55, enabled: true });
    for (model, lod, vcount, index_count) in [
        (0, 0, 65432, 361029), (0, 1, 14236, 79887),
        (4, 1, 8387, 24000), (5, 0, 79508, 407106), (5, 1, 12994, 72102),
    ] {
        src.keys.insert((model, lod), SkinKey { src_first: 0, vcount, first_index: 0, index_count, index_shift: 0, col_off: 0 });
    }
    let layout = SkinLayout::plan(&src, SKIN_REGION_WORDS, SKIN_MAX_VERTS);
    let c = |agent, model, x| SkinCand {
        card_actor: None, agent, model, pos: [x, 0., 0.], scale: 1., color_flags: [1., 1., 1., 0.],
        player_center: (model == 5).then_some([x, 1., 0.]),
    };
    (src, layout, vec![c(0, 4, 1.), c(1, 5, 2.), c(2, 0, 8.)])
}

pub(super) fn choose(s: &SkinSources, l: &SkinLayout, c: &[SkinCand]) -> Vec<SkinPick> {
    let eye = Vec3::Y;
    let mut picks = select(eye, c, s, l, [6., 34., 145., 240.], [0.; 4]);
    if let Some(pair) = Pair::plan(s, l)
        && let Some(p) = c.iter().find_map(|&a| pair.offer(&picks, a, eye, 6., None))
    {
        let base = cost(&picks);
        p.admit(&mut picks, 400_000, base);
    }
    picks
}

#[test]
fn rt_player_lod_rehomes_a_nearer_fitted_walker_without_overlapping_jobs() {
    let (src, layout, cands) = fixture();
    assert_eq!((layout.hero_slots, layout.near_slots), (4, 23));
    let picks = choose(&src, &layout, &cands);
    assert_eq!(picks.iter().map(|p| (p.agent, p.slot, p.lod)).collect::<Vec<_>>(), [(0, 5, 1), (1, 3, 0), (2, 6, 1)]);
    assert_eq!(picks[0].key, src.keys[&(4, 1)]);
    assert_eq!(choose(&src, &layout, &cands[1..])[0].lod, 0);
    let pair = Pair::plan(&src, &layout);
    for p in &picks {
        let s = p.slot as usize;
        let (v, i) = blas_capacity(&layout, pair, s);
        assert!(p.key.vcount <= v && p.key.index_count <= i);
        let job = SkJobGpu::new(p, &layout);
        assert_eq!(job.entry, p.agent | p.lod << 28);
        let end = if s == 3 { 5 } else { s + 1 };
        let (next_v, next_i) = layout.words(end);
        assert!(job.out_v as usize + 5 * p.key.vcount as usize <= next_v);
        assert!(job.out_i as usize + p.key.index_count as usize <= next_i && next_i < SKIN_TOTAL_WORDS);
    }
}

#[test]
fn rt_player_lod_keeps_legacy_allocation_on_pressure_rollback_or_ineligible_body() {
    let (mut src, layout, mut cands) = fixture();
    assert!(!requested(&["--rt-player-lod", "--no-rt-player-lod"]));
    assert!(requested(&["--no-rt-player-lod", "--rt-player-lod"]));
    let mut off = src.clone();
    off.player.as_mut().unwrap().enabled = false;
    assert_eq!(choose(&off, &layout, &cands)[1].lod, 1);
    let original = cands[1].player_center;
    for center in [None, Some([6., 1., 0.])] {
        cands[1].player_center = center;
        assert_eq!(choose(&src, &layout, &cands), choose(&off, &layout, &cands));
    }
    cands[1].player_center = original;
    for agent in 3..7 {
        cands.push(SkinCand { agent, pos: [3., 0., 0.], ..cands[2] });
    }
    assert_eq!(choose(&src, &layout, &cands), choose(&off, &layout, &cands));
    src.keys.get_mut(&(5, 0)).unwrap().vcount = 79669;
    assert!(Pair::plan(&src, &layout).is_none());
    let p = src.player.unwrap();
    let mut a = eo_agents::GpuAgent { model: 5, scale: 2., flags: eo_agents::AGENT_PLAYER, rot: [0., 0., 1., 0.], ..Default::default() };
    assert_eq!(p.camera_center(&a), Some([0., -2., 0.]));
    a.flags |= eo_agents::AGENT_HERO_CLAIMED;
    assert!(p.camera_center(&a).is_none());
}

fn cost(picks: &[SkinPick]) -> u64 {
    picks.iter().map(|p| u64::from(p.key.index_count / 3)).sum()
}

#[test]
fn rt_player_lod_never_steals_triangles_from_other_owners() {
    let (s, l, c) = fixture();
    let mut bodies = vec![c[1]];
    for agent in 3..6 {
        bodies.push(SkinCand { agent, pos: [3., 0., 0.], ..c[2] });
    }
    let mut picks = select(Vec3::Y, &bodies, &s, &l, [6., 34., 145., 240.], [0.; 4]);
    assert_eq!(cost(&picks), 385_063);
    let base = picks.clone();
    let upgrade = Pair::plan(&s, &l).unwrap().offer(&picks, c[1], Vec3::Y, 6., None).unwrap();
    assert_eq!(upgrade.admit(&mut picks, 400_000, 385_063), 0);
    assert_eq!(picks, base);
    assert_eq!(upgrade.admit(&mut picks, 496_731, 385_064), 0);
    assert_eq!(picks, base);
    assert_eq!(upgrade.admit(&mut picks, 496_731, 385_063), 111_668);
    assert_eq!(cost(&picks), 496_731);
    assert_eq!(picks[1..], base[1..]);
}
