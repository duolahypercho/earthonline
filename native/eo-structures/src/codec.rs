//! A byte encoding for the solved structures (`StructureWorld`), for the
//! joins' disk cache (`cache.rs`). Every number is written as its bits, so a
//! world read back is the world written: the same chains, sweeps, tiles and
//! indexes, and so the same meshes and the same answers to every query.
//!
//! A struct's codec lists its fields (`codec_struct!`): the encoder
//! destructures the struct and the decoder builds it, both without `..`, so a
//! field added to the struct without a codec stops the build until it is
//! listed. A hash map is written in key order, so one world always writes the
//! same bytes. The meshes a world builds on asking (`Tiles`' caches) are not
//! written; they are built again from the same sweeps on asking.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Why bytes could not be read back as a world.
#[derive(Debug)]
pub struct Bad(pub String);

impl std::fmt::Display for Bad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Bytes being read.
pub struct Dec<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Dec<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, at: 0 }
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], Bad> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| Bad(format!("short at byte {} (wanted {n})", self.at)))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    pub fn at_end(&self) -> bool {
        self.at == self.b.len()
    }

    /// The bytes read so far.
    pub fn pos(&self) -> usize {
        self.at
    }

    /// A length, checked against what is left (each item takes at least one byte or is empty).
    fn len(&mut self) -> Result<usize, Bad> {
        let n = u64::dec(self)?;
        usize::try_from(n).ok().filter(|&n| n <= self.b.len()).ok_or_else(|| Bad(format!("length {n} at byte {}", self.at)))
    }
}

/// A value written to bytes and read back exactly.
pub trait Codec: Sized {
    fn enc(&self, e: &mut Vec<u8>);
    fn dec(d: &mut Dec) -> Result<Self, Bad>;
}

macro_rules! codec_number {
    ($($t:ty),*) => {$(
        impl Codec for $t {
            fn enc(&self, e: &mut Vec<u8>) {
                e.extend_from_slice(&self.to_le_bytes());
            }
            fn dec(d: &mut Dec) -> Result<Self, Bad> {
                Ok(<$t>::from_le_bytes(d.take(std::mem::size_of::<$t>())?.try_into().expect("sized")))
            }
        }
    )*};
}
codec_number!(u8, i8, u16, u32, i32, u64, i64, f32, f64);

impl Codec for usize {
    fn enc(&self, e: &mut Vec<u8>) {
        (*self as u64).enc(e);
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        usize::try_from(u64::dec(d)?).map_err(|_| Bad("usize out of range".into()))
    }
}

impl Codec for bool {
    fn enc(&self, e: &mut Vec<u8>) {
        e.push(u8::from(*self));
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        match u8::dec(d)? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(Bad(format!("bool {b}"))),
        }
    }
}

impl Codec for String {
    fn enc(&self, e: &mut Vec<u8>) {
        self.len().enc(e);
        e.extend_from_slice(self.as_bytes());
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        let n = d.len()?;
        String::from_utf8(d.take(n)?.to_vec()).map_err(|_| Bad("string not UTF-8".into()))
    }
}

impl<T: Codec> Codec for Vec<T> {
    fn enc(&self, e: &mut Vec<u8>) {
        self.len().enc(e);
        for v in self {
            v.enc(e);
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        let n = d.len()?;
        (0..n).map(|_| T::dec(d)).collect()
    }
}

impl<T: Codec> Codec for Option<T> {
    fn enc(&self, e: &mut Vec<u8>) {
        self.is_some().enc(e);
        if let Some(v) = self {
            v.enc(e);
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        Ok(if bool::dec(d)? { Some(T::dec(d)?) } else { None })
    }
}

impl<T: Codec, const N: usize> Codec for [T; N] {
    fn enc(&self, e: &mut Vec<u8>) {
        for v in self {
            v.enc(e);
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        let v: Vec<T> = (0..N).map(|_| T::dec(d)).collect::<Result<_, _>>()?;
        v.try_into().map_err(|_| Bad("array".into()))
    }
}

impl<T: Codec> Codec for Arc<T> {
    fn enc(&self, e: &mut Vec<u8>) {
        (**self).enc(e);
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        Ok(Arc::new(T::dec(d)?))
    }
}

macro_rules! codec_tuple {
    ($($n:ident),+) => {
        impl<$($n: Codec),+> Codec for ($($n,)+) {
            #[allow(non_snake_case)]
            fn enc(&self, e: &mut Vec<u8>) {
                let ($($n,)+) = self;
                $($n.enc(e);)+
            }
            fn dec(d: &mut Dec) -> Result<Self, Bad> {
                Ok(($($n::dec(d)?,)+))
            }
        }
    };
}
codec_tuple!(A, B);
codec_tuple!(A, B, C);
codec_tuple!(A, B, C, D);

impl<K: Codec + Ord, V: Codec> Codec for BTreeMap<K, V> {
    fn enc(&self, e: &mut Vec<u8>) {
        self.len().enc(e);
        for (k, v) in self {
            k.enc(e);
            v.enc(e);
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        let n = d.len()?;
        (0..n).map(|_| Ok((K::dec(d)?, V::dec(d)?))).collect()
    }
}

/// Written in key order: one map writes the same bytes whatever its hash order.
impl<K: Codec + Ord + std::hash::Hash + Eq, V: Codec> Codec for HashMap<K, V> {
    fn enc(&self, e: &mut Vec<u8>) {
        let mut keys: Vec<&K> = self.keys().collect();
        keys.sort_unstable();
        keys.len().enc(e);
        for k in keys {
            k.enc(e);
            self[k].enc(e);
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        let n = d.len()?;
        let mut m = HashMap::with_capacity(n);
        for _ in 0..n {
            let k = K::dec(d)?;
            m.insert(k, V::dec(d)?);
        }
        Ok(m)
    }
}

/// The codec of a struct: its fields in this order, each with its own codec.
/// Fields after `skip` are not written and read back as their default (the
/// caches a world fills on asking). Every field is named, so one left out
/// stops the build.
macro_rules! codec_struct {
    ($t:path { $($f:ident),* $(,)? } $(skip { $($s:ident),* $(,)? })?) => {
        impl $crate::codec::Codec for $t {
            fn enc(&self, e: &mut Vec<u8>) {
                let Self { $($f,)* $($($s: _,)*)? } = self;
                $($crate::codec::Codec::enc($f, e);)*
            }
            fn dec(d: &mut $crate::codec::Dec) -> Result<Self, $crate::codec::Bad> {
                Ok(Self { $($f: $crate::codec::Codec::dec(d)?,)* $($($s: Default::default(),)*)? })
            }
        }
    };
}
pub(crate) use codec_struct;

/// The codec of an enum whose variants carry nothing: its variant's place.
macro_rules! codec_unit_enum {
    ($t:path { $($v:ident),+ $(,)? }) => {
        impl $crate::codec::Codec for $t {
            fn enc(&self, e: &mut Vec<u8>) {
                type E = $t;
                let mut k = 0u8;
                $(
                    if matches!(self, E::$v) {
                        return e.push(k);
                    }
                    k += 1;
                )+
                let _ = k;
                unreachable!("every variant is listed")
            }
            fn dec(d: &mut $crate::codec::Dec) -> Result<Self, $crate::codec::Bad> {
                type E = $t;
                let b = <u8 as $crate::codec::Codec>::dec(d)?;
                let all = [$(E::$v),+];
                all.into_iter().nth(usize::from(b)).ok_or_else(|| $crate::codec::Bad(format!("{} variant {b}", stringify!($t))))
            }
        }
        // a variant added to the enum and not listed here stops the build.
        const _: fn(&$t) = |v| {
            type E = $t;
            match v {
                $(E::$v)|+ => {}
            }
        };
    };
}
#[allow(unused_imports)] // invoked in this file only, by name
pub(crate) use codec_unit_enum;

// ---------------------------------------------------------------------------
// the structures' own types (those whose fields are private to their module
// list them there: clear.rs, tiles.rs, east_span.rs, merge_surface.rs,
// skyway_lights.rs, island_section.rs)

use crate::{
    Bent, BentRule, BentTwin, Bore, BorePoint, CapKind, Chain, ChainEnd, ChainKind, Column, ColumnFootprint, ColumnSite, Crossing, EndKind, Hold, Piece,
    RoadClass, Status, StreetRef, StructureMesh, StructureOptions, StructureSurface, StructureWorld, TerrainCut, TunnelLight,
};

codec_struct!(StructureWorld {
    options, chains, decks, deck_levels, levels, landmark_lanes, census, tiles, columns, clear, barrier_base, lights, cuts, cut_grid, bores, bore_grid, handoff_summary
});
codec_struct!(StructureOptions { tunnels });
codec_struct!(crate::streetscape_input::StreetscapeHandoffSummary { corridors_matched, gore_joins, lower_clearance_zones, seeded_seam_landings, audit_violations });
codec_struct!(Chain {
    shoulders, id, level, class, kind, landmark, points, cum, pieces, ends, stations, heights, grade_limits, bents, bent_columns, supports, depths,
    crossings, status, merged_with, end_wants
});
codec_struct!(crate::census::Census {
    segments, unjoined, degenerate, landmark_segments, chains, built, landmark, held, tunnels_off, held_by_reason, km, kinds, ends, bents, spans,
    mean_span_m, longest_span_m, crossings, clearance_short, min_clearance, steepest, grade_over, highest_above_ground, unknown_crossings,
    bents_by_rule, columns_by_site, street_columns, fill_bents, shared_bents, relaxed_bent_chains, same_route_ignored, section_fallbacks, joins,
    walls, passes, rounds
});
codec_struct!(crate::census::Km { built, held, landmark, tunnel_off });
codec_struct!(crate::census::Extreme { value, limit, chain, what });
codec_struct!(crate::joins::JoinStats { asked, asked_rise, dropped, passes, legs, new_junctions, caps, raised, raised_max_m, rescued, lost });
codec_struct!(ColumnFootprint { chain, bent, x, z, radius, site, street });
codec_struct!(StreetRef { entry, id, name, side });
codec_struct!(TunnelLight { chain, s, pos, half_width, floor, flux_share });
codec_struct!(TerrainCut { chain, s0, s1, ring, floor, min, max, canopy, buried_roof });
codec_struct!(Bore { chain, island_section, plaza_soffit, s0, s1, portal, points, min, max });
codec_struct!(BorePoint { x, z, s, y, nx, nz, reach });
codec_struct!(Piece { segment, key, way, name, highway, half, s0, s1, reversed });
codec_struct!(ChainEnd { kind, node, at, fixed, surface });
codec_struct!(Bent { s, rule, cap, columns, cap_width, cap_depth, joint, downspout, twin });
codec_struct!(BentTwin { chain, bent, u, carried });
codec_struct!(Column { u, x, z, radius, site, street, ground });
codec_struct!(Crossing { over, chain, freeway, s0, s1, clearance, achieved });
codec_struct!(StructureSurface { street, barrier });
codec_struct!(StructureMesh { positions, normals, colors, classes, uv, indices, eras });
codec_struct!(crate::sweep::Sweep {
    draw, st, levels, far_crossfall, sections, asphalt, east_pavement, gate_south_landing, u_offset, concrete_deck, bridge_tunnel_handoff, tint, cross, surfaces, ends, tunnel,
    era
});
codec_struct!(crate::sweep::Station {
    s, x, z, nx, nz, ox, oz, tx, tz, slope, bank, y, half, depth, ground, ground_min, fill, crown, barrier, merge_inside, joint, streak, clip, meet
});
codec_struct!(crate::tiles::Refs { runs, bents, ends, merges, skyway, east_steel, walls });
codec_struct!(crate::section::Dims {
    exposed_clearance, plaza_soffit, island, barrier_h, barrier_base, barrier_top, line_w, dash, gap, lane_state, ramp_shoulder, conv_shoulder,
    clearance_local, clearance_freeway
});
codec_struct!(crate::walls::Wall { kind, era, rgb, secs });
codec_struct!(crate::walls::Sec { p, o, s, edge, top, foot, thick });
codec_struct!(crate::section::Section { half, lines, fallback });
codec_struct!(crate::section::Line { u, w, dashed, yellow, edge });
codec_struct!(crate::tunnel::TunnelInfo { covered, beside, wall, back, twin, kerb, island_section, plaza_soffit, bridge_handoff, upper_soffits });
codec_struct!(eo_data::sim_source::TrafficDeckLane { width, points });

codec_unit_enum!(RoadClass { Motorway, MotorwayLink, Trunk, Other });
codec_unit_enum!(ChainKind { Deck, Below, Tunnel, Landmark });
codec_unit_enum!(ColumnSite { OffPaving, Median, ParkingLane, FurnitureZone });
codec_unit_enum!(EndKind { Paved, Landmark, Shared, Free });
codec_unit_enum!(BentRule { OffPaving, Median, Kerbside, Straddle });
codec_unit_enum!(CapKind { TBeam, Integral, Outrigger });
codec_unit_enum!(crate::sweep::Draw { Deck, AtGrade, Landmark, Tunnel });
codec_unit_enum!(crate::walls::Kind { Cut, Fill, Leg, Skirt });
codec_unit_enum!(crate::LandmarkDeck { GoldenGate, BayBridgeUpper, BayBridgeLower });

impl Codec for Status {
    fn enc(&self, e: &mut Vec<u8>) {
        match self {
            Status::Built => e.push(0),
            Status::Held(h) => {
                e.push(1);
                h.enc(e);
            }
            Status::TunnelOff => e.push(2),
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::dec(d)? {
            0 => Status::Built,
            1 => Status::Held(Hold::dec(d)?),
            2 => Status::TunnelOff,
            b => return Err(Bad(format!("Status variant {b}"))),
        })
    }
}

impl Codec for Hold {
    fn enc(&self, e: &mut Vec<u8>) {
        match self {
            Hold::EndTooLow { over } => {
                e.push(0);
                over.enc(e);
            }
            Hold::Grade => e.push(1),
            Hold::NoSourcedClearance => e.push(2),
            Hold::UnknownCrossing { with } => {
                e.push(3);
                with.enc(e);
            }
            Hold::NoBentRoom { span } => {
                e.push(4);
                span.enc(e);
            }
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::dec(d)? {
            0 => Hold::EndTooLow { over: String::dec(d)? },
            1 => Hold::Grade,
            2 => Hold::NoSourcedClearance,
            3 => Hold::UnknownCrossing { with: String::dec(d)? },
            4 => Hold::NoBentRoom { span: u32::dec(d)? },
            b => return Err(Bad(format!("Hold variant {b}"))),
        })
    }
}

impl Codec for crate::IslandTunnelSection {
    fn enc(&self, e: &mut Vec<u8>) {
        match *self {
            Self::Vault { half_width, wall, crown } => {
                e.push(0);
                (half_width, wall, crown).enc(e);
            }
            Self::Flat { clearance } => {
                e.push(1);
                clearance.enc(e);
            }
        }
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::dec(d)? {
            0 => {
                let (half_width, wall, crown) = <(f64, f64, f64)>::dec(d)?;
                Self::Vault { half_width, wall, crown }
            }
            1 => Self::Flat { clearance: f64::dec(d)? },
            b => return Err(Bad(format!("IslandTunnelSection variant {b}"))),
        })
    }
}

/// The street's openings (eo-street `RoadOpenings`), in the street world
/// cache's own encoding (eo-street `world_cache`), as one run of bytes.
impl Codec for eo_street::road_openings::RoadOpenings {
    fn enc(&self, e: &mut Vec<u8>) {
        let mut b = Vec::new();
        eo_street::world_cache::Codec::put(self, &mut b);
        b.enc(e);
    }
    fn dec(d: &mut Dec) -> Result<Self, Bad> {
        let b = Vec::<u8>::dec(d)?;
        let r = &mut eo_street::world_cache::Reader::new(&b);
        let o = <Self as eo_street::world_cache::Codec>::get(r).filter(|_| r.at_end());
        o.ok_or_else(|| Bad("road openings".into()))
    }
}

// the joins the street was built again with (eo-street `joins`)
codec_struct!(eo_street::joins::StructureJoins { ends });
codec_struct!(eo_street::joins::StructureEnd { at, line, half, closed, segment, rise, cut });
codec_struct!(eo_street::joins::Rise { to, grade });

/// The world's bytes.
pub fn encode(w: &StructureWorld) -> Vec<u8> {
    let mut e = Vec::with_capacity(64 << 20);
    w.enc(&mut e);
    e
}

/// A world from its bytes (all of them).
pub fn decode(b: &[u8]) -> Result<StructureWorld, Bad> {
    let mut d = Dec::new(b);
    let w = StructureWorld::dec(&mut d)?;
    if !d.at_end() {
        return Err(Bad(format!("{} bytes left over", b.len() - d.at)));
    }
    Ok(w)
}
