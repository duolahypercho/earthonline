//! A car's crash record on the wire (`--car-damage`, CM11): the reliable message
//! `proto::msg::CAR_DAMAGE` the server sends a client for each car it holds whose record
//! changed (eo-player damage.rs). One message carries one car's whole record, at most
//! `MAX_BYTES`, under one packet's reliable budget, so a full record never waits on a split.
//!
//! Layout (little endian): u8 `CAR_DAMAGE`, u32 network id, u16 rev, u32 touched step, f32
//! mass (kg), u8 hits, u8 dents; each hit: point 3 x i16 (mm, the car's own frame), push
//! 3 x i8 (/127), f32 energy (J), u16 closing speed (cm/s), u16 other mass (kg), u32 step,
//! u8 hits merged (255 and more: 255), slide 3 x i8 (2 cm, to 2.54 m; CM11's scuffs run along
//! it); each dent: u32 step, point 3 x i16 (mm), push 3 x i8, f32 energy (J), u16 width (mm),
//! f32 depth (m), f32 radius (m), u16 crush zone (mm). Every client decodes the same bytes to
//! the same record. Not sent: whom a hit was with (`DamageHit::other`, a world's own key; a
//! client draws an online car's scuffs without the other car's paint).
//!
//! (`--crash-crumple`) The upper half of the dents' count says how many of them, the last ones,
//! still fold: a client that predicts its own car leaves those to the crash it has under way.

use crate::bits::{ByteReader, PutLe};
use crate::proto::msg;
use eo_player::crash_marks::Dent;
use eo_player::damage::{DamageHit, DamageRecord, MAX_DENTS_PER_CAR, MAX_HITS_PER_CAR};
use eo_player::tuning::FIXED_STEP_S;
use glam::DVec3;

const HEADER_BYTES: usize = 1 + 4 + 2 + 4 + 4 + 1 + 1;
const HIT_BYTES: usize = 6 + 3 + 4 + 2 + 2 + 4 + 1 + 3;
/// The slide's unit on the wire, m.
const SLIDE_M: f64 = 0.02;
const DENT_BYTES: usize = 4 + 6 + 3 + 4 + 2 + 4 + 4 + 2;
/// The largest message: a full record.
pub const MAX_BYTES: usize = HEADER_BYTES + MAX_HITS_PER_CAR * HIT_BYTES + MAX_DENTS_PER_CAR * DENT_BYTES;

fn put_mm(out: &mut Vec<u8>, p: [f64; 3]) {
    for v in p {
        out.put_u16((v * 1000.0).round().clamp(-32767.0, 32767.0) as i16 as u16);
    }
}

fn put_dir(out: &mut Vec<u8>, d: [f64; 3]) {
    for v in d {
        out.put_u8((v * 127.0).round().clamp(-127.0, 127.0) as i8 as u8);
    }
}

fn mm_u16(v: f64) -> u16 {
    (v * 1000.0).round().clamp(0.0, 65535.0) as u16
}

fn mm(r: &mut ByteReader) -> Option<DVec3> {
    let mut v = [0.0; 3];
    for c in &mut v {
        *c = f64::from(r.u16().ok()? as i16) / 1000.0;
    }
    Some(DVec3::from(v))
}

fn dir(r: &mut ByteReader) -> Option<DVec3> {
    let mut v = [0.0; 3];
    for c in &mut v {
        *c = f64::from(r.u8().ok()? as i8) / 127.0;
    }
    Some(DVec3::from(v).normalize_or_zero())
}

fn slide(r: &mut ByteReader) -> Option<[f32; 3]> {
    let mut v = [0.0; 3];
    for c in &mut v {
        *c = (f64::from(r.u8().ok()? as i8) * SLIDE_M) as f32;
    }
    Some(v)
}

/// The message for car `id`'s record (its first `MAX_HITS_PER_CAR` hits and
/// `MAX_DENTS_PER_CAR` dents, all a record holds).
pub fn write(id: u32, r: &DamageRecord) -> Vec<u8> {
    write_folding(id, r, 0)
}

/// The same with the last `folding` of its dents still folding (`DamageBook::settled`).
pub fn write_folding(id: u32, r: &DamageRecord, folding: usize) -> Vec<u8> {
    let (hits, dents) = (&r.hits[..r.hits.len().min(MAX_HITS_PER_CAR)], &r.dents[..r.dents.len().min(MAX_DENTS_PER_CAR)]);
    let mut m = Vec::with_capacity(MAX_BYTES);
    m.put_u8(msg::CAR_DAMAGE);
    m.put_u32(id);
    m.put_u16(r.rev);
    m.put_u32(r.touched);
    m.put_f32(r.mass_kg);
    m.put_u8(hits.len() as u8);
    m.put_u8((dents.len() | folding.min(dents.len()) << 4) as u8);
    for h in hits {
        put_mm(&mut m, h.point.map(f64::from));
        put_dir(&mut m, h.dir.map(f64::from));
        m.put_f32(h.energy_j);
        m.put_u16((h.closing_mps * 100.0).round().clamp(0.0, 65535.0) as u16);
        m.put_u16(h.other_kg.round().clamp(0.0, 65535.0) as u16);
        m.put_u32(h.tick);
        m.put_u8(h.hits.min(255) as u8);
        for v in h.slide {
            m.put_u8((f64::from(v) / SLIDE_M).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    for d in dents {
        m.put_u32((d.time_s / FIXED_STEP_S).round().max(0.0) as u32);
        put_mm(&mut m, d.point.to_array());
        put_dir(&mut m, d.inward.to_array());
        m.put_f32(d.energy_j as f32);
        m.put_u16(mm_u16(d.width_m));
        m.put_f32(d.depth_m as f32);
        m.put_f32(d.radius_m as f32);
        m.put_u16(mm_u16(d.zone_m));
    }
    m
}

/// A record message (its first byte `msg::CAR_DAMAGE`): the car's network id and record.
pub fn read(m: &[u8]) -> Option<(u32, DamageRecord)> {
    read_folding(m).map(|(id, r, _)| (id, r))
}

/// The same, and how many of its dents, the last ones, still fold.
pub fn read_folding(m: &[u8]) -> Option<(u32, DamageRecord, usize)> {
    if m.first() != Some(&msg::CAR_DAMAGE) {
        return None;
    }
    let mut r = ByteReader::new(&m[1..]);
    let id = r.u32().ok()?;
    let mut rec = DamageRecord { rev: r.u16().ok()?, touched: r.u32().ok()?, mass_kg: r.f32().ok()?, ..Default::default() };
    let (nh, nd) = (usize::from(r.u8().ok()?), usize::from(r.u8().ok()?));
    let (nd, folding) = (nd & 15, nd >> 4);
    if nh > MAX_HITS_PER_CAR || nd > MAX_DENTS_PER_CAR || folding > nd {
        return None;
    }
    for _ in 0..nh {
        let point = mm(&mut r)?.as_vec3().to_array();
        let dir = dir(&mut r)?.as_vec3().to_array();
        rec.hits.push(DamageHit {
            point,
            dir,
            energy_j: r.f32().ok()?,
            closing_mps: f32::from(r.u16().ok()?) / 100.0,
            other_kg: f32::from(r.u16().ok()?),
            tick: r.u32().ok()?,
            hits: u16::from(r.u8().ok()?),
            slide: slide(&mut r)?,
            other: None,
        });
    }
    for _ in 0..nd {
        let time_s = f64::from(r.u32().ok()?) * FIXED_STEP_S;
        let point = mm(&mut r)?;
        let inward = dir(&mut r)?;
        rec.dents.push(Dent {
            time_s,
            point,
            inward,
            energy_j: f64::from(r.f32().ok()?),
            width_m: f64::from(r.u16().ok()?) / 1000.0,
            depth_m: f64::from(r.f32().ok()?),
            radius_m: f64::from(r.f32().ok()?),
            zone_m: f64::from(r.u16().ok()?) / 1000.0,
        });
    }
    (r.remaining() == 0).then_some((id, rec, folding))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> DamageRecord {
        let hit = |k: usize| DamageHit {
            point: [0.9 - 0.2 * k as f32, 0.5, 2.43],
            dir: [0.0, 0.0, -1.0],
            energy_j: 6645.4 + k as f32,
            closing_mps: 4.15,
            other_kg: 1575.0,
            tick: 61 + k as u32,
            hits: 1 + 300 * (k == 1) as u16,
            slide: [0.42 - 0.1 * k as f32, -0.03, 0.0],
            other: None,
        };
        let dent = |k: usize| Dent {
            time_s: (61 + k) as f64 * FIXED_STEP_S,
            point: DVec3::new(-0.8 + 0.3 * k as f64, 0.53, -2.42),
            inward: DVec3::new(0.6, 0.0, 0.8),
            energy_j: 3322.7,
            width_m: 1.389,
            depth_m: 0.0306,
            radius_m: 1.547,
            zone_m: 0.712,
        };
        DamageRecord {
            mass_kg: 1574.9,
            hits: (0..MAX_HITS_PER_CAR).map(hit).collect(),
            dents: (0..MAX_DENTS_PER_CAR).map(dent).collect(),
            rev: 65535,
            touched: 4_000_000_000,
        }
    }

    #[test]
    fn car_damage_a_full_record_fits_one_packets_reliable_budget() {
        let m = write(net_id(), &full());
        assert_eq!(m.len(), MAX_BYTES);
        // conn.rs frames each reliable message with 4 bytes and sends none past the budget.
        assert!(MAX_BYTES + 4 <= crate::conn::RELIABLE_BUDGET, "{MAX_BYTES} bytes");
        println!("a full record: {MAX_BYTES} bytes of {} (header {HEADER_BYTES}, hit {HIT_BYTES}, dent {DENT_BYTES})", crate::conn::RELIABLE_BUDGET - 4);
    }

    fn net_id() -> u32 {
        crate::snapshot::net_id(crate::snapshot::CLASS_CAR, 123_456)
    }

    #[test]
    fn car_damage_round_trips_within_its_quantisation() {
        let sent = full();
        let (id, got) = read(&write(net_id(), &sent)).unwrap();
        assert_eq!(id, net_id());
        assert_eq!((got.rev, got.touched, got.mass_kg), (sent.rev, sent.touched, sent.mass_kg));
        assert_eq!((got.hits.len(), got.dents.len()), (sent.hits.len(), sent.dents.len()));
        for (a, b) in sent.hits.iter().zip(&got.hits) {
            for k in 0..3 {
                assert!((a.point[k] - b.point[k]).abs() <= 0.0005 && (a.dir[k] - b.dir[k]).abs() <= 0.01);
            }
            assert_eq!((a.energy_j, a.other_kg, a.tick, a.hits.min(255)), (b.energy_j, b.other_kg, b.tick, b.hits));
            assert!((a.closing_mps - b.closing_mps).abs() <= 0.005);
            assert!((0..3).all(|k| (a.slide[k] - b.slide[k]).abs() <= 0.5 * SLIDE_M as f32 + 1e-6), "{:?} -> {:?}", a.slide, b.slide);
            assert_eq!(b.other, None, "whom it was with is not sent");
        }
        for (a, b) in sent.dents.iter().zip(&got.dents) {
            assert!((a.time_s - b.time_s).abs() < 1e-9);
            assert!(a.point.distance(b.point) <= 0.001 && a.inward.distance(b.inward) <= 0.01);
            assert!((a.energy_j - b.energy_j).abs() <= 1e-3 * a.energy_j && (a.width_m - b.width_m).abs() <= 0.0005);
            assert!((a.depth_m - b.depth_m).abs() <= 1e-6 && (a.radius_m - b.radius_m).abs() <= 1e-6);
            assert!((a.zone_m - b.zone_m).abs() <= 0.0005);
        }
        // Dents that still fold are said so in the count's free half, and change nothing else.
        for folding in [0, 1, MAX_DENTS_PER_CAR] {
            let bytes = write_folding(net_id(), &sent, folding);
            assert_eq!(bytes.len(), MAX_BYTES);
            assert_eq!(read_folding(&bytes), Some((id, got.clone(), folding)));
        }
        // Decoding is a function of the bytes: a second decode (another client) is identical,
        // and re-encoding what was decoded gives the same bytes.
        let bytes = write(net_id(), &sent);
        assert_eq!(read(&bytes), read(&bytes));
        assert_eq!(write(id, &got), bytes);
    }

    #[test]
    fn car_damage_rejects_other_and_broken_messages() {
        let bytes = write(net_id(), &full());
        assert!(read(&bytes[..bytes.len() - 1]).is_none(), "truncated");
        assert!(read(&[bytes.as_slice(), &[0]].concat()).is_none(), "trailing bytes");
        assert!(read(&[msg::TRAVEL_REPLY, 0, 0]).is_none(), "another message");
        let empty = write(net_id(), &DamageRecord::default());
        assert_eq!(read(&empty).unwrap().1, DamageRecord::default());
    }
}
