//! Stockton Street Tunnel, OSM 417099350 (one two-way bore). The paired
//! fixture rows at the tiled walls and the exposed vault are visible in
//! mliu92 (2019) and Dllu (2020). The latter also shows some discrete
//! overhead lights. Neither photograph establishes their output or spacing.
//! https://commons.wikimedia.org/wiki/File:5635_Mid-Stockton_(47674299572).jpg
//! https://commons.wikimedia.org/wiki/File:South_portal_of_the_Stockton_Tunnel,_San_Francisco_at_night_dllu.jpg
//! Caltrans 34C0044 records separate pedestrian openings at each portal.
//! https://dot-ca.contentdm.oclc.org/digital/collection/p16436coll2/id/561/
//! The city engineer's cross-section (1915, p. 118) differs from today's
//! modeled bore. Attach to the actual mesh spring line above each walkway.
//! https://www.usmodernist.org/AECA/AECA-1915-04.pdf#page=121

use super::{Builder, Chain, LIGHT_DROP_M, SPRING_M, StructureClass, Sweep, TunnelInfo, WALL_TILE_TINT, mesh};
use crate::{ChainKind, TunnelLight};
use std::sync::OnceLock;

const STOCKTON: &str = "417099350";

fn enabled(args: impl Iterator<Item = impl AsRef<str>>) -> bool {
    let mut on = false;
    for arg in args {
        match arg.as_ref() {
            "--stockton-side-lighting" => on = true,
            "--no-stockton-side-lighting" => return false,
            _ => {}
        }
    }
    on
}

fn stockton(c: &Chain) -> bool {
    c.kind == ChainKind::Tunnel && !c.pieces.is_empty() && c.pieces.iter().all(|p| p.way == STOCKTON)
}

pub(super) fn explicitly_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::args().any(|a| a == "--no-stockton-side-lighting"))
}

pub(super) fn applies(c: &Chain) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled(std::env::args())) && stockton(c)
}

// Keep the existing arch vertices and material on the lower wall, with the
// same concrete as the cut above. Only the wall marker suppresses the crown glint.
pub(super) fn lining(b: &mut Builder, sw: &Sweep, part: &[usize], info: &TunnelInfo, lod: u8) {
    let section = |st: &super::Station| super::bore_outline(sw, st, info, super::station_index(sw, st), lod, false);
    mesh::strip(b, sw, part, StructureClass::Concrete, WALL_TILE_TINT, &|st| section(st)[..2].to_vec());
    mesh::strip(b, sw, part, StructureClass::Concrete, sw.tint, &|st| {
        let p = section(st);
        p[1..p.len() - 1].to_vec()
    });
    mesh::strip(b, sw, part, StructureClass::Concrete, WALL_TILE_TINT, &|st| {
        let p = section(st);
        p[p.len() - 2..].to_vec()
    });
}

// The existing model supplies the longitudinal stations and aperture size.
// Put the bracket back against each wall and the lens one drop below the spring.
pub(super) fn rows(sw: &Sweep, info: &TunnelInfo, groups: Vec<TunnelLight>) -> Vec<TunnelLight> {
    groups.into_iter().flat_map(|group| {
        let st = sw.lerp(group.s);
        let [left, right] = info.wall[super::station_index(sw, &st)];
        [left - LIGHT_DROP_M, -right + LIGHT_DROP_M].map(|u| TunnelLight {
            pos: st.at(u, st.y + SPRING_M - LIGHT_DROP_M),
            flux_share: group.flux_share * 0.5,
            ..group
        })
    }).collect()
}

pub(super) fn fixtures(b: &mut Builder, c: &Chain, sw: &Sweep, info: &TunnelInfo, idx: &[usize]) {
    let (Some(&first), Some(&last)) = (idx.first(), idx.last()) else { return };
    let range = sw.st[first].s..sw.st[last].s;
    let groups = super::light_groups(c, sw).into_iter().filter(|l| range.contains(&l.s)).collect();
    for lamp in rows(sw, info, groups) {
        let st = sw.lerp(lamp.s);
        let [x, y, z] = lamp.pos;
        let u = (x - st.x) * st.nx + (z - st.z) * st.nz;
        super::fixture(b, &st, [x, y + LIGHT_DROP_M, z], u, LIGHT_DROP_M, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StructureOptions, cache, joins_tests, synthetic};

    #[test]
    fn stockton_switch_is_opt_in_and_rekeys_baked_lights() {
        let on = "--stockton-side-lighting";
        let off = "--no-stockton-side-lighting";
        assert!(!enabled(std::iter::empty::<&str>()));
        assert!(enabled([on].into_iter()));
        assert!(!enabled([off, on].into_iter()));
        assert!(!enabled([on, off].into_iter()));
        assert_ne!(cache::switch_values(&[on.into()]), cache::switch_values(&[]));
        assert_ne!(cache::switch_values(&[on.into()]), cache::switch_values(&[on.into(), off.into()]));
    }

    #[test]
    fn stockton_wall_rows_share_flux_and_meet_the_lenses_at_both_levels() {
        let w = joins_tests::meshed_on(&joins_tests::hill_tunnel(), StructureOptions { tunnels: true });
        let mut c = synthetic::built(&w, "501").clone();
        assert!(!stockton(&c));
        for piece in &mut c.pieces {
            piece.way = STOCKTON.to_string();
        }
        assert!(stockton(&c));
        let sw = w.tiles.sweeps[c.id as usize].as_ref().unwrap();
        let info = sw.tunnel.as_ref().unwrap();
        let groups = super::super::light_groups(&c, sw);
        let lamps = rows(sw, info, groups.clone());
        assert!(!groups.is_empty());
        assert_eq!(lamps.len(), 2 * groups.len());
        for (pair, group) in lamps.chunks_exact(2).zip(&groups) {
            assert_eq!(pair[0].flux_share + pair[1].flux_share, group.flux_share);
            let st = sw.lerp(group.s);
            for (lamp, side) in pair.iter().zip([1., -1.]) {
                assert_eq!((lamp.chain, lamp.s), (group.chain, group.s));
                let u = (lamp.pos[0] - st.x) * st.nx + (lamp.pos[2] - st.z) * st.nz;
                assert!(side * u > st.half);
                assert!((side * u + LIGHT_DROP_M - group.half_width).abs() < 1e-6);
                assert!((lamp.pos[1] + LIGHT_DROP_M - group.floor - SPRING_M).abs() < 1e-6);
            }
        }
        for idx in &sw.levels[..2] {
            let mut b = Builder::default();
            // Half-open runs in adjacent tiles must not duplicate the boundary station.
            let mid = idx.len() / 2;
            fixtures(&mut b, &c, sw, info, &idx[..=mid]);
            fixtures(&mut b, &c, sw, info, &idx[mid..]);
            let lenses: Vec<_> = b.m.positions.iter().zip(&b.m.colors)
                .filter_map(|(p, color)| (color.to_le_bytes()[..3] == super::super::LUMINAIRE_RGB).then_some(*p))
                .collect();
            assert_eq!(lenses.len(), lamps.len() * 4);
            for (quad, lamp) in lenses.chunks_exact(4).zip(&lamps) {
                for axis in 0..3 {
                    let mid = quad.iter().map(|p| f64::from(p[axis])).sum::<f64>() / 4.;
                    assert!((mid - lamp.pos[axis]).abs() < 1e-4);
                }
            }
        }
    }
}
