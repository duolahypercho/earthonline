//! (`--car-damage`, CM11's drawing; Docs/CAR-MATERIALS-PLAN.md 11.4) The dented and scuffed cars
//! drawn this frame and each one's block: cage offsets for the vertex stage (eo-render
//! agents_dents.rs) and the crash marks for the fragment stage (agents_marks.wgsl: scuffs and
//! the other car's paint, broken lamps, cracked and fallen glass).
//!
//! A car's dents are its damage record's (eo-player `damage::DamageBook`, keyed by the car: a
//! local world's traffic id, `PLAYER_KEY` and the index for the player's own cars; online the
//! network id, the server's copy). Its cage points' offsets are eo-player
//! `crash_marks::drawn_offsets` of its dents, slid clear of its tyres
//! and their gradients fitted (eo-agents `dent_stream::draw_block`). A block is made again only when
//! its record's revision or its car's body changes; the GPU's copy only then too.
//!
//! Traffic uses its feed slot. Player cars use their index in the extras immediately after
//! the feed. Every filter remaps those indices before the draw list is uploaded.
use eo_agents::GpuAgent;
use eo_agents::automotive::dent_stream::{DentModel, DentStream, WheelSolid, car_block, draw_block, held_tyres};
use eo_agents::feed::{DamageMark, MARK_DENT, MARK_SCUFF, VehicleSlot, mark_paint};
use eo_player::crash_marks::{Dent, drawn_offsets};
use eo_player::damage::{DamageBook, DamageHit, DamageRecord, MERGE_RADIUS_M, WORLD_KEY};
use eo_render::agents_dents::{DentDraw, MAX_DENTED};
use std::collections::HashMap;

/// (CM11's first known fault: at 50 km/h the parts inside showed through the crushed corner)
/// The deepest a dent is drawn. The record keeps its whole depth (0.54 to 0.74 m at 50 km/h, as
/// deep as its zone); drawn that deep, the outer panels pass behind parts that stay put (a
/// lamp's housing, the bumper's beam, the arch liner) and those show through the corner. Half of
/// it was the parts' long triangles, which a vertex stage cannot bend: the cook cuts them now
/// (eo-agents `dent_stream::split_long`). The rest is the zone itself: the closer the drawn depth
/// comes to it, the thinner everything in it is squeezed. So a dent is drawn at most
/// `DRAWN_CRUSH_FRACTION` of its crush zone (`Dent::zone_m`, the class's deepest measured barrier
/// crush) along the car, `DRAWN_SIDE_FRACTION` across it, and never past `DRAWN_DEPTH_M`; and the
/// zone's first `DRAWN_STACK_FRACTION` goes back whole. At 50 km/h that is 0.30 to 0.41 m into a
/// front, where the uncut bodies were held to 0.19 to 0.26 m.
///
/// Estimates, measured on the 15 caged bodies at 50 km/h: the share of the rays along a dent
/// where a surface a centimetre or more inside shows, as the mean and the worst body. Uncut at
/// 0.35 of the zone (what was drawn), then cut at 0.55 squeezed evenly, then as drawn: a wall
/// 0.014 and 0.048, 0.038 and 0.130, 0.014 and 0.038; a pole 0.089 and 0.193, 0.061 and 0.125,
/// 0.051 and 0.100; a corner 0.011 and 0.036, 0.033 and 0.058, 0.036 and 0.058. The side, uncut,
/// then cut at 0.55 and as drawn at 0.35: 0.090 and 0.172, 0.048 and 0.086, 0.015 and 0.045. At
/// 0.60 a corner passes the 0.08 the test holds a body to, and at 0.40 from the side one body
/// shows more than it did (`dent_layers_keep_their_order`).
pub use eo_player::crash_marks::DRAWN_DEPTH_M;

pub use eo_player::crash_marks::{DRAWN_CRUSH_FRACTION, drawn_depth};

/// A car's cage points' offsets as drawn, before the tyres hold them (`draw_block`).
pub fn car_offsets(points: &[[f32; 3]], dents: &[Dent]) -> Vec<[f32; 3]> {
    drawn_offsets(points, dents, &eo_player::vehicle::settings::crash_uneven())
}

/// A record's crash marks (its scuffs, then its dents), as instance `instance`'s; each scuff
/// with the paint `paint` gives for whom it was with (0: none known).
pub(crate) fn record_marks(r: &DamageRecord, instance: u32, paint: impl Fn(Option<u64>) -> u32, out: &mut Vec<DamageMark>) {
    // a scuff as long as the contact was wide: the width of a dent of the same hit (an entry
    // and a dent within the record's merge radius), half of it as the scuff's `radius_m`
    let half_width = |h: &DamageHit| {
        let at = glam::DVec3::from(h.point.map(f64::from));
        r.dents.iter().filter(|d| d.point.distance(at) < MERGE_RADIUS_M).map(|d| 0.5 * d.width_m as f32).fold(0.0, f32::max)
    };
    out.extend(r.hits.iter().map(|h| DamageMark { instance, kind: MARK_SCUFF, point: h.point, dir: h.dir, radius_m: half_width(h), energy_j: h.energy_j, slide: h.slide, paint: paint(h.other), ..Default::default() }));
    // (a skin of the moment bares no paint)
    out.extend(r.dents.iter().filter(|d| d.energy_j > 0.0).map(|d| DamageMark {
        instance,
        kind: MARK_DENT,
        point: d.point.as_vec3().to_array(),
        depth_m: drawn_depth(d) as f32,
        dir: d.inward.as_vec3().to_array(),
        radius_m: d.radius_m as f32,
        energy_j: d.energy_j as f32,
        zone_m: d.zone_m as f32,
        ..Default::default()
    }));
}

/// (CM11's marks) A scuffed car's block when it has no dent, or its body no cage: its tyres
/// (none without a cage) and its marks, no cage points (the vertex stage leaves it as it is).
pub fn marks_block(model: Option<&DentModel>, marks: &[DamageMark]) -> Vec<[u32; 4]> {
    car_block(&[], &[], &model.map_or([WheelSolid::default(); 4], |m| held_tyres(&m.wheels)), marks)
}

#[derive(Default)]
pub struct DentCars {
    /// The records with an entry (a scuff) or a dent, as `publish` last saw them.
    records: HashMap<u64, DamageRecord>,
    /// Each one's block: (its revision, the body it was made for, its scuffs' paints as found,
    /// the block).
    blocks: HashMap<u64, (u16, u32, u64, Vec<[u32; 4]>)>,
    /// The cars to find besides (one_car.rs), by record key.
    pub watched: Vec<u64>,
    /// This frame's marked and watched cars, by record key and current draw index.
    found: Vec<(u64, usize)>,
    /// (CM11's paint transfer) The paint of each car a record's entry was with, as last found
    /// drawn (`feed::mark_paint`); kept while some record names it.
    paints: HashMap<u64, u32>,
}

impl DentCars {
    /// The records of `book` with a mark (copied when their revision changed).
    pub fn publish(&mut self, book: &DamageBook) {
        let marked = |k, r: &DamageRecord| !r.dents.is_empty() || !r.hits.is_empty() || !book.elastic_skin(k).is_empty();
        self.records.retain(|k, _| book.get(*k).is_some_and(|r| marked(*k, r)));
        for (k, r) in book.iter() {
            if marked(k, r) && self.records.get(&k).is_none_or(|old| old.rev != r.rev) {
                let mut drawn = r.clone();
                drawn.dents.extend_from_slice(book.elastic_skin(k));
                self.records.insert(k, drawn);
            }
        }
        self.blocks.retain(|k, _| self.records.contains_key(k));
        let named: Vec<u64> = self.records.values().flat_map(|r| r.hits.iter().filter_map(|h| h.other)).collect();
        self.paints.retain(|k, _| named.contains(k));
    }

    /// Retire the old simulation's IDs and pose matches. Retained cars keep their damage.
    pub fn retire(&mut self, retired: impl Fn(u64) -> bool) {
        self.records.retain(|&key, _| !retired(key));
        self.blocks.retain(|&key, _| !retired(key));
        self.paints.retain(|&key, _| !retired(key));
        for record in self.records.values_mut() {
            record.retire_peers(&retired);
        }
        self.found.clear();
    }

    /// This frame's marked cars: the traffic in `base` (the feed's list as posed) by its slots,
    /// and the cars in `extras` a record names (`(key, place, body)`, the body as drawn there);
    /// and the paint of each car drawn that a record's entry was with.
    pub fn find(&mut self, base: &[GpuAgent], slots: &[VehicleSlot], extras: &[GpuAgent], named: &[(u64, usize, u32)]) {
        self.found.clear();
        if !self.finding() {
            return;
        }
        let moving = slots.iter().filter_map(|s| Some((s.id, s.index, base.get(s.index)?)));
        let own = named.iter().filter_map(|&(key, i, model)| Some((key, base.len() + i, extras.get(i).filter(|a| a.model == model)?)));
        self.see(moving.chain(own));
    }

    /// Whether any car is to be found this frame.
    pub fn finding(&self) -> bool {
        !self.records.is_empty() || !self.watched.is_empty()
    }

    /// The marked and watched ones of `cars` (key, place in the list, instance), found; and the
    /// paint of each that a record's entry was with.
    pub fn see<'a>(&mut self, cars: impl Iterator<Item = (u64, usize, &'a GpuAgent)>) {
        for (key, i, a) in cars {
            if self.records.contains_key(&key) || self.watched.contains(&key) {
                self.found.push((key, i));
            }
            if key != WORLD_KEY && self.records.values().any(|r| r.hits.iter().any(|h| h.other == Some(key))) {
                self.paints.insert(key, mark_paint(a.color));
            }
        }
    }

    /// The cars found, with their places in the list.
    pub fn found(&self) -> &[(u64, usize)] {
        &self.found
    }

    /// Each removal shifts later cars, including the extras. A hidden car
    /// must never transfer its damage to an identical car still in view.
    pub fn removed(&mut self, indices: &[usize]) {
        if indices.is_empty() { return; }
        self.found.retain_mut(|(_, i)| {
            let n = indices.partition_point(|&removed| removed < *i);
            if indices.get(n).copied() == Some(*i) { return false; }
            *i -= n;
            true
        });
    }

    /// Run the draw list's actual predicate once. Only track removals while
    /// there are visible candidates for damage.
    pub fn filter(&mut self, base: &[GpuAgent], out: &mut Vec<GpuAgent>, mut keep: impl FnMut(&GpuAgent) -> bool) {
        debug_assert!(out.is_empty());
        if self.found.is_empty() {
            out.extend(base.iter().copied().filter(keep));
            return;
        }
        let mut removed = Vec::new();
        for (i, agent) in base.iter().enumerate() {
            if keep(agent) {
                out.push(*agent);
            } else {
                removed.push(i);
            }
        }
        self.removed(&removed);
    }

    /// The paint of whom an entry was with, as found (0: the world, or not found drawn).
    fn paint_of(paints: &HashMap<u64, u32>, other: Option<u64>) -> u32 {
        other.and_then(|k| paints.get(&k)).copied().unwrap_or(0)
    }

    /// The found cars in `list` (the agents uploaded), nearest `focus` first, at most
    /// `MAX_DENTED`, each with its block (made now when its record, its body or a scuff's paint
    /// as found changed). A car whose body has no cage is drawn undented, its marks drawn.
    pub fn draws(&mut self, dents: &DentStream, list: &[GpuAgent], focus: [f64; 3]) -> Vec<DentDraw<'_>> {
        let mut at: Vec<(f32, u32, u64, u32)> = Vec::new(); // (distance², place, key, body)
        for &(key, i) in self.found.iter().filter(|(key, _)| self.records.contains_key(key)) {
            let Some(car) = list.get(i) else { continue };
            let d = [0, 1, 2].map(|k| car.pos[k] - focus[k] as f32);
            at.push((d[0] * d[0] + d[1] * d[1] + d[2] * d[2], i as u32, key, car.model));
        }
        at.sort_by(|a, b| a.0.total_cmp(&b.0));
        at.truncate(MAX_DENTED);
        let uneven = eo_player::vehicle::settings::crash_uneven();
        let uneven = [uneven.lean, uneven.bow, uneven.point].iter().fold(0u64, |h, x| h.rotate_left(21) ^ x.to_bits());
        for &(_, _, key, model) in &at {
            let Some(r) = self.records.get(&key) else { continue };
            // the scuffs' paints as found, folded (a paint found later makes the block again, and so
            // does a live edit of how dents fold)
            let paints = r.hits.iter().fold(uneven, |h, x| h.rotate_left(13) ^ u64::from(Self::paint_of(&self.paints, x.other)));
            if self.blocks.get(&key).is_some_and(|b| b.0 == r.rev && b.1 == model && b.2 == paints) {
                continue;
            }
            let mut marks = Vec::new();
            record_marks(r, 0, |o| Self::paint_of(&self.paints, o), &mut marks); // (the block's own car: instance 0)
            marks.truncate(eo_render::agents_dents::MAX_MARKS);
            let dm = dents.model(model);
            let block = match dm {
                Some(dm) if !r.dents.is_empty() => {
                    let mut block = draw_block(dm, &mut car_offsets(&dm.points, &r.dents), &marks).0;
                    // the two front wheels' bend, in the header's last word (agents_dents.wgsl)
                    let bent = |i: usize| (eo_player::crash_marks::wheel_bend(&r.dents, glam::Vec3::from(dm.wheels[i].centre).as_dvec3()) * 65535.0) as u32;
                    block[0][3] = bent(0) | bent(1) << 16;
                    block
                }
                _ => marks_block(dm, &marks),
            };
            self.blocks.insert(key, (r.rev, model, paints, block));
        }
        at.iter()
            .filter_map(|&(_, agent, key, _)| {
                self.blocks.get(&key).map(|(rev, model, paints, block)| DentDraw { agent, key, rev: (u64::from(*rev) | u64::from(*model) << 16) ^ paints.rotate_left(48), block })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::automotive::cages::{Cage, Cages, root};
    use eo_agents::automotive::dent_stream::{SPLIT_M, STEER_MARGIN_M, WHEEL_MARGIN_M, WheelSolid, body_words, clamp_to_wheels, cook_to_cage, split_long, wheel_depth, wheel_solids, word_offsets};
    use eo_player::crash_marks::{Contact, CrashMarks, Crush, DRAWN_SIDE_FRACTION, SETTLE_S, cage_offsets, folded_offsets};
    use eo_player::traffic_contact::TrafficModel;
    use glam::{DVec3, Vec3};

    /// One body's level 0 as CM11's sheet hits it: its cooked vertices (positions, wheel parts),
    /// their four weights and the cage's eight, and the dents at 4, 15 and 50 km/h.
    struct Body {
        name: String,
        cage: Cage,
        pos: Vec<Vec3>,
        tris: Vec<u32>,
        wheel: Vec<bool>,
        four: Vec<[u32; 4]>,
        eight: Vec<usize>, // (the body's own vertices, not the cuts')
        wheels: [WheelSolid; 4],
        dents: Vec<(f64, Vec<Dent>)>,
    }

    /// CM11's sheet (eo-player examples/crash_marks_sheet.rs): the whole kinetic energy at the
    /// speed into a fixed object, 0.5 m wide, a quarter metre in from the left at the front,
    /// 0.46 m up, straight back.
    fn sheet_dents(body: &str, cage: &[[f32; 3]]) -> Vec<(f64, Vec<Dent>)> {
        let model = TrafficModel::from_body(body);
        let crush = Crush::for_model(model);
        let mass = model.reference().mass_kg;
        let left = cage.iter().map(|p| p[0] as f64).fold(f64::MIN, f64::max);
        let front = cage.iter().map(|p| p[2] as f64).fold(f64::MIN, f64::max);
        let point = DVec3::new(left - 0.25, 0.46, front);
        [4.0, 15.0, 50.0]
            .map(|kmh: f64| {
                let v = kmh / 3.6;
                let mut marks = CrashMarks::new(crush);
                marks.contact(&Contact { time_s: 0.0, point, inward: DVec3::NEG_Z, energy_j: 0.5 * mass * v * v, width_m: 0.5 });
                marks.settle(SETTLE_S);
                (kmh, marks.dents().to_vec())
            })
            .to_vec()
    }

    /// Every caged body of fleet v4 and the studio cars at level 0, its long triangles cut as the
    /// cook cuts them or left whole (None: the cages are not fetched).
    fn bodies(cut: bool) -> Option<Vec<Body>> {
        use eo_agents::catalog::AgentsJs;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cages = Cages::compiled().unwrap();
        let r = root(&repo).filter(|r| cages.bodies.values().flat_map(|b| &b.lods).all(|f| f.at(r).is_some_and(|p| p.is_file())))?;
        let v4 = AgentsJs::load_fleet(true).unwrap();
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let mut jobs: Vec<(String, eo_agents::catalog::Lod)> = vec![];
        for (set, js) in [("", &v4), ("studio/", &studio)] {
            for (id, b) in &js.vehicles {
                if Cages::required(&b.lods[0].url) && !jobs.iter().any(|(_, l)| l.url == b.lods[0].url) {
                    jobs.push((format!("{set}{id}"), b.lods[0].clone()));
                }
            }
        }
        let lamps = eo_agents::vehicles::LampColours::from_js(&v4);
        let out = std::thread::scope(|s| {
            let hs: Vec<_> = jobs
                .iter()
                .map(|(name, l)| {
                    let (cages, r, repo, lamps) = (&cages, &r, &repo, &lamps);
                    s.spawn(move || {
                        let glb = eo_agents::catalog::read_verified(repo, &l.asset()).unwrap();
                        let mut body = eo_agents::vehicles::cook_body_with(&glb, lamps, true).unwrap();
                        let cage = Cage::parse(&cages.bodies[&l.url].lods[0].read(r).unwrap()).unwrap();
                        let map = cook_to_cage(&body.prims, &cage.primitives).unwrap();
                        let mut four = body_words(&cage, &body.prims).unwrap();
                        if cut {
                            split_long(&mut body, &mut four, &cage.points, SPLIT_M);
                        }
                        let id = name.rsplit('/').next().unwrap();
                        let dents = sheet_dents(id, &cage.points);
                        Body {
                            name: name.clone(),
                            pos: body.vertices.iter().map(|v| Vec3::from(v.pos)).collect(),
                            tris: body.opaque.iter().chain(&body.glass).copied().collect(),
                            wheel: body.vertices.iter().map(|v| (1..=8).contains(&((v.tag >> 16) & 0xff))).collect(),
                            four,
                            eight: map.iter().map(|&c| c as usize).collect(),
                            wheels: wheel_solids(&body.vertices),
                            dents,
                            cage,
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        Some(out)
    }

    /// Each vertex's offset from all eight of the cage file's weights.
    fn eight_offsets(b: &Body, moved: &[[f32; 3]]) -> Vec<Vec3> {
        b.eight
            .iter()
            .map(|&c| {
                let words = &b.cage.words[c * b.cage.k..(c + 1) * b.cage.k];
                words.iter().fold(Vec3::ZERO, |o, &w| {
                    let wt = (w >> 16) as f32 / 65535.0;
                    if wt > 0.0 { o + Vec3::from(moved[(w & 0xffff) as usize]) * wt } else { o }
                })
            })
            .chain(word_offsets(&b.four[b.eight.len()..], moved).into_iter().map(Vec3::from))
            .collect()
    }

    /// The surfaces a dent moves, in their order along it: rays along the dent `n` on a 5 mm
    /// grid across the moved part, each hitting the body's triangles at rest and as moved (the
    /// moves are along `n` only, so a ray meets the same triangles). Returns (neighbouring
    /// surfaces a centimetre or more apart at rest (separate parts, not a panel's own shells), those whose order the move swapped: a
    /// surface passing through another, what lay behind it showing).
    fn layer_order(b: &Body, moved: &[Vec3], n: Vec3) -> (usize, usize, usize, usize) {
        const STEP: f32 = 0.005;
        let (u, v) = n.any_orthonormal_pair();
        let lat = |p: Vec3| glam::Vec2::new(p.dot(u), p.dot(v));
        // across the moved part (a little round it)
        let (mut lo, mut hi) = (glam::Vec2::splat(f32::MAX), glam::Vec2::splat(f32::MIN));
        for (p, o) in b.pos.iter().zip(moved) {
            if *o != Vec3::ZERO {
                lo = lo.min(lat(*p));
                hi = hi.max(lat(*p));
            }
        }
        if lo.x > hi.x {
            return (0, 0, 0, 0);
        }
        let (lo, hi) = (lo - 0.05, hi + 0.05);
        let mut rays: HashMap<(i32, i32), Vec<(f32, f32)>> = HashMap::new();
        for t in b.tris.chunks(3) {
            let k = [t[0] as usize, t[1] as usize, t[2] as usize];
            let q = k.map(|i| lat(b.pos[i]));
            let (tlo, thi) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
            if thi.x < lo.x || thi.y < lo.y || tlo.x > hi.x || tlo.y > hi.y {
                continue;
            }
            let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let rest = k.map(|i| b.pos[i].dot(n));
            let now = k.map(|i| (b.pos[i] + moved[i]).dot(n));
            for gx in (tlo.x / STEP).ceil() as i32..=(thi.x / STEP).floor() as i32 {
                for gy in (tlo.y / STEP).ceil() as i32..=(thi.y / STEP).floor() as i32 {
                    let g = glam::Vec2::new(gx as f32 * STEP, gy as f32 * STEP);
                    let w1 = (g - q[0]).perp_dot(q[2] - q[0]) / area;
                    let w2 = (q[1] - q[0]).perp_dot(g - q[0]) / area;
                    let w0 = 1.0 - w1 - w2;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let at = |d: [f32; 3]| w0 * d[0] + w1 * d[1] + w2 * d[2];
                    rays.entry((gx, gy)).or_default().push((at(rest), at(now)));
                }
            }
        }
        let (mut pairs, mut swapped, mut moved_rays, mut shown) = (0, 0, 0, 0);
        for hits in rays.values_mut() {
            hits.sort_by(|a, b| a.0.total_cmp(&b.0));
            for w in hits.windows(2) {
                if w[1].0 - w[0].0 < 0.01 || (w[0].0 == w[0].1 && w[1].0 == w[1].1) {
                    continue;
                }
                pairs += 1;
                if w[1].1 < w[0].1 {
                    swapped += 1;
                }
            }
            // seen from outside along the dent: is the outermost surface now one that lay a
            // centimetre or more inside it?
            if hits.iter().any(|h| h.0 != h.1) {
                moved_rays += 1;
                let front = hits.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                if front.0 - hits[0].0 >= 0.01 {
                    shown += 1;
                }
            }
        }
        (pairs, swapped, moved_rays, shown)
    }

    /// The panel vertices a dent takes into a tyre (deeper than at rest by over a millimetre).
    fn into_tyres(b: &Body, moved: &[Vec3]) -> usize {
        b.pos
            .iter()
            .zip(moved)
            .zip(&b.wheel)
            .filter(|((p, o), wheel)| !**wheel && **o != Vec3::ZERO && b.wheels.iter().any(|w| wheel_depth(w, **p + **o, 0.0) > wheel_depth(w, **p, 0.0) + 0.001))
            .count()
    }

    /// A drawn dent follows its crush zone and stays dented: the short-zone van and compact SUV
    /// draw shallower than the longer-zone bodies, a zone longer than any measured stops at the
    /// ceiling, and a shallow hit is unchanged. The outer cage still moves the corner.
    #[test]
    fn drawn_dents_follow_the_crush_zone_and_keep_the_shell_dented() {
        let dent = |depth, zone| Dent { time_s: 0.0, point: DVec3::ZERO, inward: DVec3::NEG_Z, energy_j: 1.0, width_m: 0.5, depth_m: depth, radius_m: 0.5, zone_m: zone };
        let van = drawn_depth(&dent(0.9, 0.542));
        let suv = drawn_depth(&dent(0.9, 0.627));
        let sedan = drawn_depth(&dent(0.9, 0.738));
        assert!((van - 0.542 * DRAWN_CRUSH_FRACTION).abs() < 1e-9 && (0.28..0.32).contains(&van), "{van}");
        assert!((suv - 0.627 * DRAWN_CRUSH_FRACTION).abs() < 1e-9 && (0.32..0.37).contains(&suv), "{suv}");
        assert!((sedan - 0.738 * DRAWN_CRUSH_FRACTION).abs() < 1e-9 && (0.38..DRAWN_DEPTH_M).contains(&sedan), "{sedan}");
        assert_eq!(drawn_depth(&dent(0.9, 1.2)), DRAWN_DEPTH_M, "the ceiling");
        assert!((drawn_depth(&dent(0.17, 0.738)) - 0.17).abs() < 1e-9, "a 15 km/h dent is under both bounds");
        assert_eq!(drawn_depth(&dent(0.9, 0.0)), 0.0);
        // from the side, less of the zone
        let side = drawn_depth(&Dent { inward: DVec3::NEG_X, ..dent(0.9, 0.738) });
        assert!((side - 0.738 * DRAWN_SIDE_FRACTION).abs() < 1e-9, "{side}");
        // The drawn cage still moves the front corner.
        let corner = Dent { point: DVec3::new(0.7, 0.5, 2.4), radius_m: 0.55, ..dent(0.717, 0.738) };
        let moved = drawn_offsets(&[[0.7, 0.5, 2.4], [0.0, 0.5, 0.0]], &[corner], &eo_player::crash_marks::Uneven::default());
        assert!(moved[0][2] < -0.35 && moved[1] == [0.0; 3], "{moved:?}");
    }

    /// (CM11's two known faults, measured on every caged body at level 0, at 4, 15 and 50 km/h)
    /// Drawn as `DentCars` and the vertex stage draw them, the inside shows through a dent's
    /// corner no more than the record's own offsets showed it and on under 8 in a hundred of its
    /// rays (the whole depth showed up to 28 at 50 km/h); no panel goes into a tyre; and four
    /// weights a vertex move it within a millimetre of the cage file's eight on average. Into a
    /// pole at 50 km/h the bodies show no more of their insides on average, and from the side none
    /// shows more, than uncut and held to 0.35 of the zone (what was drawn until the long
    /// triangles were cut).
    #[test]
    fn dent_layers_keep_their_order() {
        let Some(bodies) = bodies(true) else {
            eprintln!("vehicle cages are not fetched; skipped");
            return;
        };
        assert_eq!(bodies.len(), 15, "15 caged bodies");
        // (evidence: `EO_CAR_DENTS_WRITE=FILE` writes each body's cage offsets as drawn, in CM11's
        // sheet's shape, for eo-render's tests/car_dents.rs to draw)
        if let Ok(path) = std::env::var("EO_CAR_DENTS_WRITE") {
            let rows: Vec<serde_json::Value> = bodies
                .iter()
                .flat_map(|b| b.dents.iter().map(move |(kmh, dents)| serde_json::json!({ "body": b.name, "kmh": kmh, "offsets": car_offsets(&b.cage.points, dents) })))
                .collect();
            std::fs::write(&path, serde_json::to_vec(&rows).unwrap()).unwrap();
        }
        let share = |(_, _, rays, shown): (usize, usize, usize, usize)| shown as f64 / rays.max(1) as f64;
        let mut worst = (0.0f64, String::new());
        for b in &bodies {
            for (kmh, dents) in &b.dents {
                let Some(d) = dents.first() else { continue };
                let n = d.inward.as_vec3();
                let rest: Vec<[f32; 3]> = b.pos.iter().map(|p| p.to_array()).collect();
                // the vertex stage's hold: each moved vertex kept off the tyres (agents_dents.wgsl)
                let hold = |v: Vec<Vec3>| -> Vec<Vec3> {
                    let mut o: Vec<[f32; 3]> = v.iter().map(|x| x.to_array()).collect();
                    clamp_to_wheels(&rest, &mut o, &b.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
                    o.into_iter().map(Vec3::from).collect()
                };
                // before: the record's offsets as CM11's sheet drew them
                let raw = cage_offsets(&b.cage.points, dents);
                let before: Vec<Vec3> = word_offsets(&b.four, &raw).into_iter().map(Vec3::from).collect();
                // after: as drawn (`DentCars::draws`, then the vertex stage)
                let mut drawn = car_offsets(&b.cage.points, dents);
                let held = clamp_to_wheels(&b.cage.points, &mut drawn, &b.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
                let after = hold(word_offsets(&b.four, &drawn).into_iter().map(Vec3::from).collect());
                // (not the cage: the whole depth with all eight weights, and with each vertex at
                // its own depth, both held off the tyres)
                let eight = hold(eight_offsets(b, &raw));
                let mut own = cage_offsets(&rest, dents);
                for (o, w) in own.iter_mut().zip(&b.wheel) {
                    if *w {
                        *o = [0.0; 3];
                    }
                }
                let own = hold(own.into_iter().map(Vec3::from).collect());
                let (lb, la) = (layer_order(b, &before, n), layer_order(b, &after, n));
                let (tb, ta) = (into_tyres(b, &before), into_tyres(b, &after));
                // four weights against eight, on the record's own offsets
                let eight_raw = eight_offsets(b, &raw);
                let mut err: Vec<f32> = before.iter().zip(&eight_raw).filter(|(_, e)| **e != Vec3::ZERO).map(|(f, e)| (*f - *e).length()).collect();
                err.sort_by(f32::total_cmp);
                let pick = |q: f32| err.get(((err.len() as f32 - 1.0) * q) as usize).copied().unwrap_or(0.0) * 1e3;
                let mean_err = err.iter().sum::<f32>() / err.len().max(1) as f32 * 1e3;
                eprintln!(
                    "dents: {:24} {kmh:>4} km/h, {:.3} m deep: inside shown {:.4} -> {:.4} of the rays (eight weights {:.4}, per vertex {:.4}); into tyres {tb} -> {ta} vertices ({held} cage points held); 4 vs 8 weights: mean {mean_err:.3} mm, 99% {:.2} mm, max {:.2} mm",
                    b.name,
                    d.depth_m,
                    share(lb),
                    share(la),
                    share(layer_order(b, &eight, n)),
                    share(layer_order(b, &own, n)),
                    pick(0.99),
                    pick(1.0)
                );
                assert_eq!(ta, 0, "{} {kmh} km/h: a panel drawn into a tyre", b.name);
                assert!(share(la) <= share(lb).max(0.01) + 0.005, "{} {kmh} km/h: more of the inside shows drawn than as the record has it", b.name);
                assert!(share(la) < 0.08, "{} {kmh} km/h: {:.4} of the dent's rays show the inside", b.name, share(la));
                assert!(mean_err < 1.0, "{} {kmh} km/h: four weights {mean_err:.3} mm from eight on average", b.name);
                if share(la) > worst.0 {
                    worst = (share(la), format!("{} {kmh} km/h", b.name));
                }
            }
        }
        eprintln!("dents: the most of a dent's rays showing the inside as drawn: {:.4} ({})", worst.0, worst.1);
        let whole = self::bodies(false).unwrap();
        let uneven = eo_player::vehicle::settings::crash_uneven();
        let was = |points: &[[f32; 3]], d: &Dent| folded_offsets(points, &[Dent { depth_m: d.depth_m.min(0.30).min(0.35 * d.zone_m), ..*d }], &uneven);
        let is = |points: &[[f32; 3]], d: &Dent| drawn_offsets(points, &[*d], &uneven);
        for (what, x, along) in [("a pole", 0.2, DVec3::NEG_Z), ("the side", f64::MAX, DVec3::NEG_X)] {
            let each = |bodies: &[Body], offsets: &(dyn Fn(&[[f32; 3]], &Dent) -> Vec<[f32; 3]> + Sync)| -> Vec<f64> {
                std::thread::scope(|s| {
                    let hs: Vec<_> = bodies
                        .iter()
                        .map(|b| {
                            s.spawn(move || {
                                let most = |k: usize| b.cage.points.iter().map(|p| f64::from(p[k])).fold(f64::MIN, f64::max);
                                let point = if along.z != 0.0 { DVec3::new(x, 0.46, most(2)) } else { DVec3::new(most(0), 0.5, 0.3) };
                                let model = TrafficModel::from_body(b.name.rsplit('/').next().unwrap());
                                let v = 50.0 / 3.6;
                                let mut marks = CrashMarks::new(Crush::for_model(model));
                                marks.contact(&Contact { time_s: 0.0, point, inward: along, energy_j: 0.5 * model.reference().mass_kg * v * v, width_m: if along.z != 0.0 { 0.3 } else { 0.6 } });
                                marks.settle(SETTLE_S);
                                let mut cage = offsets(&b.cage.points, &marks.dents()[0]);
                                clamp_to_wheels(&b.cage.points, &mut cage, &b.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
                                let rest: Vec<[f32; 3]> = b.pos.iter().map(|p| p.to_array()).collect();
                                let mut o = word_offsets(&b.four, &cage);
                                clamp_to_wheels(&rest, &mut o, &b.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
                                let o: Vec<Vec3> = o.into_iter().map(Vec3::from).collect();
                                share(layer_order(b, &o, along.as_vec3()))
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                })
            };
            let (before, after) = (each(&whole, &was), each(&bodies, &is));
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            for (b, (was, is)) in bodies.iter().zip(before.iter().zip(&after)) {
                eprintln!("dents: {} into {what} at 50 km/h: the inside shows on {was:.4} of the rays uncut at the old depth, {is:.4} as drawn", b.name);
                assert!(along.z != 0.0 || *is <= was + 0.005, "{} {what}: {is:.4} of the rays show the inside, {was:.4} before", b.name);
            }
            assert!(mean(&after) <= mean(&before), "{what}: {:.4} of the rays show the inside, {:.4} before", mean(&after), mean(&before));
        }
    }

    /// (evidence, CM11's marks) eo-player's fixture records (`EO_CAR_MARKS_RECORDS`, written by
    /// `car_damage_marks_fixture_records`) as the play draws them on the studio sedan: its cage
    /// points' offsets (`car_offsets`) and its marks (`record_marks`, the paint left for the
    /// drawing to set), into `EO_CAR_MARKS_WRITE` for eo-render's tests/car_marks.rs. Nothing
    /// without both, or without the cages.
    #[test]
    fn marks_fixture_blocks() {
        let (Ok(input), Ok(output)) = (std::env::var("EO_CAR_MARKS_RECORDS"), std::env::var("EO_CAR_MARKS_WRITE")) else {
            eprintln!("car marks: EO_CAR_MARKS_RECORDS and EO_CAR_MARKS_WRITE not set; nothing written");
            return;
        };
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cages = Cages::compiled().unwrap();
        let Some(r) = root(&repo) else {
            eprintln!("car marks: the vehicle cages are not fetched; nothing written");
            return;
        };
        let mut studio = eo_agents::catalog::AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let url = &studio.vehicles["sedan"].lods[0].url;
        let cage = Cage::parse(&cages.bodies[url].lods[0].read(&r).unwrap()).unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
        let f3 = |v: &serde_json::Value| -> [f32; 3] { std::array::from_fn(|k| v[k].as_f64().unwrap() as f32) };
        let d3 = |v: &serde_json::Value| DVec3::from(f3(v).map(f64::from));
        let f = |v: &serde_json::Value| v.as_f64().unwrap();
        let mut out = vec![];
        for row in &rows {
            let hits = row["hits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| DamageHit {
                    point: f3(&h["point"]),
                    dir: f3(&h["dir"]),
                    energy_j: f(&h["energy_j"]) as f32,
                    closing_mps: f(&h["closing_mps"]) as f32,
                    other_kg: f(&h["other_kg"]) as f32,
                    tick: h["tick"].as_u64().unwrap() as u32,
                    hits: h["hits"].as_u64().unwrap() as u16,
                    slide: f3(&h["slide"]),
                    other: None,
                })
                .collect();
            let dents: Vec<Dent> = row["dents"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| Dent { time_s: f(&d["time_s"]), point: d3(&d["point"]), inward: d3(&d["inward"]), energy_j: f(&d["energy_j"]), width_m: f(&d["width_m"]), depth_m: f(&d["depth_m"]), radius_m: f(&d["radius_m"]), zone_m: f(&d["zone_m"]) })
                .collect();
            let record = DamageRecord { mass_kg: f(&row["mass_kg"]) as f32, hits, dents, rev: 1, touched: 0 };
            let mut marks = Vec::new();
            record_marks(&record, 0, |_| 0, &mut marks);
            let rows4: Vec<[u32; 4]> = marks.iter().flat_map(|m| bytemuck::cast::<DamageMark, [[u32; 4]; 4]>(*m)).collect();
            out.push(serde_json::json!({
                "place": row["place"], "kmh": row["kmh"], "car": row["car"], "other": row["other"], "body": "studio/sedan",
                "offsets": car_offsets(&cage.points, &record.dents), "marks": rows4,
            }));
        }
        std::fs::write(&output, serde_json::to_vec(&out).unwrap()).unwrap();
        eprintln!("car marks: {} cars' blocks written ({} cage points)", out.len(), cage.points.len());
    }

    /// The hits of the newest cars' proof: where, which way, and how wide, on a body whose
    /// cage spans `lo..hi`.
    fn zones(lo: DVec3, hi: DVec3) -> [(&'static str, DVec3, DVec3, f64); 4] {
        [
            ("front", DVec3::new(0.0, 0.46, hi.z), DVec3::NEG_Z, 0.6),
            ("side", DVec3::new(hi.x, 0.6, 0.0), DVec3::NEG_X, 0.6),
            ("rear", DVec3::new(0.0, 0.6, lo.z), DVec3::Z, 0.6),
            ("corner", DVec3::new(hi.x - 0.2, 0.46, hi.z - 0.2), DVec3::new(-1.0, 0.0, -1.0).normalize(), 0.4),
        ]
    }

    /// Every one of the newest cars, from its own model (a listed cage, or the kit
    /// `build_kit.py --parts cage` made of its GLB), hit front, side, rear and corner at 10, 25
    /// and 45 mph: the dent grows with the speed, is drawn where the hit was and nowhere at the
    /// far end, shows the inside on under 8 in a hundred of its rays, and puts no panel in a tyre.
    #[test]
    fn dents_of_the_newest_cars_grow_where_they_were_hit() {
        use eo_agents::automotive::masks::kit;
        use eo_agents::catalog::AgentsJs;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cages = Cages::compiled().unwrap();
        let newest = ["sedan", "sedanSport", "wagon", "deliveryVan", "sedanLuxe", "patrolSedan", "cityBus"];
        let folder = root(&repo);
        if !folder.as_ref().is_some_and(|p| p.exists()) && !kit::root().is_some_and(|p| p.exists()) {
            // The clean install must load each real body without publishing
            // dent weights for a cage it does not have.
            use eo_agents::library::{CookOptions, Library, PeopleSource};
            let opts = CookOptions {
                fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true,
                sf_city_bus: true, car_damage: true, far_body: true, ..Default::default()
            };
            let lib = Library::load_opts(&repo, None, &PeopleSource::Off, opts).unwrap();
            for id in newest {
                let model = lib.model(id).unwrap_or_else(|| panic!("{id} missing from the fleet"));
                let lod = &lib.meta.vehicle_lods[id][0];
                assert!(lib.triangles(lib.models[model as usize].meshes[0]) > 0, "{id}");
                assert!(lib.dents.as_ref().and_then(|d| d.model(model)).is_none(), "{id}");
                if Cages::required(&lod.url) {
                    let note = eo_agents::automotive::cages::not_fetched_note(&lod.url, folder.as_deref());
                    assert!(lib.meta.vehicle_notes.contains(&note), "{note}");
                }
            }
            return;
        }
        let r = folder.expect("the installed fleet needs the shared crash cages");
        let mut js = AgentsJs::load_fleet(true).unwrap();
        js.apply_studio_cars().unwrap();
        js.apply_sf_patrol_sedan().unwrap();
        js.apply_fleet_v5().unwrap();
        js.apply_city_bus().unwrap();
        let lamps = eo_agents::vehicles::LampColours::from_js(&js);
        let mut missing = vec![];
        println!("{:<12} {:<6} {:>4} {:>8} {:>8} {:>8} {:>6}", "car", "hit", "mph", "record m", "drawn m", "from m", "inside");
        for id in newest {
            let l = &js.vehicles[id].lods[0];
            let cage = match cages.bodies.get(&l.url) {
                Some(c) => Some(Cage::parse(&c.lods[0].read(&r).unwrap()).unwrap()),
                None => kit::of(&l.sha256).unwrap().and_then(|k| k.read_cage().unwrap()),
            };
            let Some(cage) = cage else {
                missing.push(id);
                continue;
            };
            let glb = eo_agents::catalog::read_verified(&repo, &l.asset()).unwrap();
            let mut cooked = eo_agents::vehicles::cook_body_with(&glb, &lamps, true).unwrap();
            let mut four = body_words(&cage, &cooked.prims).unwrap();
            let own = four.len().min(cooked.vertices.len());
            four.extend(cooked.vertices[own..].iter().map(|v| eo_agents::automotive::dent_stream::point_words(&cage.points, Vec3::from(v.pos))));
            split_long(&mut cooked, &mut four, &cage.points, SPLIT_M);
            let b = Body {
                name: id.into(),
                pos: cooked.vertices.iter().map(|v| Vec3::from(v.pos)).collect(),
                tris: cooked.opaque.iter().chain(&cooked.glass).copied().collect(),
                wheel: cooked.vertices.iter().map(|v| (1..=8).contains(&((v.tag >> 16) & 0xff))).collect(),
                four,
                eight: vec![],
                wheels: wheel_solids(&cooked.vertices),
                dents: vec![],
                cage,
            };
            let span = |f: fn(f64, f64) -> f64, from: f64| DVec3::from_array(std::array::from_fn(|k| b.cage.points.iter().map(|p| f64::from(p[k])).fold(from, f)));
            let (lo, hi) = (span(f64::min, f64::MAX), span(f64::max, f64::MIN));
            let model = TrafficModel::from_body(id);
            let rest: Vec<[f32; 3]> = b.pos.iter().map(|p| p.to_array()).collect();
            for (zone, point, inward, width_m) in zones(lo, hi) {
                let (mut record, mut drawn_m) = (0.0, 0.0);
                for mph in [10.0, 25.0, 45.0] {
                    let v = mph * 0.447_04;
                    let mut marks = CrashMarks::new(Crush::for_model(model));
                    marks.contact(&Contact { time_s: 0.0, point, inward, energy_j: 0.5 * model.reference().mass_kg * v * v, width_m });
                    marks.settle(SETTLE_S);
                    let dents = marks.dents().to_vec();
                    let depth = dents.first().map_or(0.0, |d| d.depth_m);
                    let mut cage_moved = car_offsets(&b.cage.points, &dents);
                    clamp_to_wheels(&b.cage.points, &mut cage_moved, &b.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
                    let mut o = word_offsets(&b.four, &cage_moved);
                    clamp_to_wheels(&rest, &mut o, &b.wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
                    let o: Vec<Vec3> = o.into_iter().map(Vec3::from).collect();
                    let (most, at) = o.iter().enumerate().map(|(i, m)| (f64::from(m.length()), i)).fold((0.0, 0), |a, c| if c.0 > a.0 { c } else { a });
                    let from = b.pos[at].as_dvec3().distance(point);
                    // the far side of the body from the hit stays as it was
                    let along = |p: Vec3| (p.as_dvec3() - point).dot(inward);
                    let reach = b.pos.iter().map(|p| along(*p)).fold(0.0, f64::max);
                    let far = b.pos.iter().zip(&o).filter(|(p, _)| along(**p) > 0.75 * reach).map(|(_, m)| m.length()).fold(0.0, f32::max);
                    let (_, _, rays, shown) = layer_order(&b, &o, inward.as_vec3());
                    let inside = shown as f64 / rays.max(1) as f64;
                    println!("{id:<12} {zone:<6} {mph:>4} {depth:>8.3} {most:>8.3} {from:>8.2} {inside:>6.3}");
                    let why = format!("{id} {zone} {mph} mph");
                    // past its class's deepest measured crush a body folds no further (van, wagon and the
                    // sedans reach it at 25 or 45 mph): grows up to 25 mph, never less after
                    assert!(if mph < 30.0 { depth > record } else { depth >= record }, "{why}: the record's dent does not grow: {depth} m after {record} m");
                    // and visibly deeper into a front or a rear at 45 mph than at 25
                    if mph > 30.0 && matches!(zone, "front" | "rear") && id != "cityBus" {
                        assert!(most > drawn_m + 0.01, "{why}: drawn no deeper than at 25 mph: {most} m after {drawn_m} m");
                    }
                    assert!(most >= drawn_m - 0.005, "{why}: drawn shallower than a slower hit: {most} m after {drawn_m} m");
                    assert!(o.iter().all(|m| m.is_finite()), "{why}");
                    if most > 0.02 {
                        let radius = dents[0].radius_m + dents[0].zone_m;
                        assert!(from <= radius, "{why}: the deepest move is {from} m from the hit");
                        assert!(far < 0.01, "{why}: the far side moved {far} m");
                    }
                    assert!(inside < 0.08, "{why}: {inside:.4} of the dent's rays show the inside");
                    assert_eq!(into_tyres(&b, &o), 0, "{why}: a panel drawn into a tyre");
                    (record, drawn_m) = (depth, most);
                }
            }
        }
        assert!(missing.is_empty(), "no cage for {missing:?}: scripts/assets/enhance-vehicles/build_kit.py --glb <its lod0> --parts cage");
    }

    /// (measure only) What shows through a struck side or rear, by material: the van's side and
    /// the sedan's rear corner as deep as a 50 km/h hit leaves them, looked at straight and from
    /// 40 degrees either side.
    #[test]
    fn what_shows_through_a_struck_car() {
        use eo_agents::automotive::masks::kit;
        use eo_agents::catalog::AgentsJs;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let cages = Cages::compiled().unwrap();
        let Some(r) = root(&repo).filter(|r| r.exists() || kit::root().is_some_and(|p| p.exists())) else {
            eprintln!("vehicle cages are not fetched; skipped");
            return;
        };
        let mut js = AgentsJs::load_fleet(true).unwrap();
        js.apply_studio_cars().unwrap();
        js.apply_fleet_v5().unwrap();
        let lamps = eo_agents::vehicles::LampColours::from_js(&js);
        for (id, zone) in [("deliveryVan", 1), ("sedan", 2)] {
            let l = &js.vehicles[id].lods[0];
            let cage = match cages.bodies.get(&l.url) {
                Some(c) => Cage::parse(&c.lods[0].read(&r).unwrap()).unwrap(),
                None => kit::of(&l.sha256).unwrap().and_then(|k| k.read_cage().unwrap()).expect("a cage"),
            };
            let glb = eo_agents::catalog::read_verified(&repo, &l.asset()).unwrap();
            let mut cooked = eo_agents::vehicles::cook_body_with(&glb, &lamps, true).unwrap();
            eo_agents::vehicles::mend_normals(&mut cooked);
            let hidden = eo_agents::vehicles::hide_inner_paint(&mut cooked);
            let mut four = body_words(&cage, &cooked.prims).unwrap();
            let own = four.len().min(cooked.vertices.len());
            four.extend(cooked.vertices[own..].iter().map(|v| eo_agents::automotive::dent_stream::point_words(&cage.points, Vec3::from(v.pos))));
            split_long(&mut cooked, &mut four, &cage.points, SPLIT_M);
            let sunk = eo_agents::automotive::dent_stream::sink_inner(&cooked, &mut four);
            println!("through {id}: {sunk} of {} vertices lie under the skin and move further", cooked.vertices.len());
            let span = |f: fn(f64, f64) -> f64, from: f64| DVec3::from_array(std::array::from_fn(|k| cage.points.iter().map(|p| f64::from(p[k])).fold(from, f)));
            let (lo, hi) = (span(f64::min, f64::MAX), span(f64::max, f64::MIN));
            let (name, point, inward, width_m) = zones(lo, hi)[zone];
            let model = TrafficModel::from_body(id);
            let v = 50.0 / 3.6;
            let mut marks = CrashMarks::new(Crush::for_model(model));
            marks.contact(&Contact { time_s: 0.0, point, inward, energy_j: 0.3 * model.reference().mass_kg * v * v, width_m: width_m.max(1.2) });
            marks.settle(SETTLE_S);
            let wheels = wheel_solids(&cooked.vertices);
            let mut cage_moved = car_offsets(&cage.points, marks.dents());
            clamp_to_wheels(&cage.points, &mut cage_moved, &wheels, WHEEL_MARGIN_M, STEER_MARGIN_M);
            let moved: Vec<Vec3> = word_offsets(&four, &cage_moved).into_iter().map(Vec3::from).collect();
            let pos: Vec<Vec3> = cooked.vertices.iter().map(|v| Vec3::from(v.pos)).collect();
            let tris: Vec<u32> = cooked.opaque.iter().chain(&cooked.glass).copied().collect();
            let deepest = moved.iter().map(|m| m.length()).fold(0.0, f32::max);
            for turn in [0.0f32, 40.0, -40.0] {
                let n = glam::Quat::from_rotation_y(turn.to_radians()) * inward.as_vec3();
                let (u, w) = n.any_orthonormal_pair();
                const STEP: f32 = 0.01;
                // per ray: (depth now, depth at rest, triangle) of the frontmost, and the
                // frontmost depth at rest
                let mut rays: HashMap<(i32, i32), (f32, f32, usize, f32, bool)> = HashMap::new();
                for (ti, t) in tris.chunks(3).enumerate() {
                    let k = [t[0] as usize, t[1] as usize, t[2] as usize];
                    let q = k.map(|i| glam::Vec2::new(pos[i].dot(u), pos[i].dot(w)));
                    let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
                    if area.abs() < 1e-9 {
                        continue;
                    }
                    let (tlo, thi) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
                    let hit = k.iter().any(|&i| moved[i].length() > 0.01);
                    for gx in (tlo.x / STEP).ceil() as i32..=(thi.x / STEP).floor() as i32 {
                        for gy in (tlo.y / STEP).ceil() as i32..=(thi.y / STEP).floor() as i32 {
                            let g = glam::Vec2::new(gx as f32 * STEP, gy as f32 * STEP);
                            let w1 = (g - q[0]).perp_dot(q[2] - q[0]) / area;
                            let w2 = (q[1] - q[0]).perp_dot(g - q[0]) / area;
                            if 1.0 - w1 - w2 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                                continue;
                            }
                            let at = |d: [f32; 3]| (1.0 - w1 - w2) * d[0] + w1 * d[1] + w2 * d[2];
                            let rest = at(k.map(|i| pos[i].dot(n)));
                            let now = at(k.map(|i| (pos[i] + moved[i]).dot(n)));
                            let e = rays.entry((gx, gy)).or_insert((now, rest, ti, rest, hit));
                            e.3 = e.3.min(rest);
                            e.4 |= hit;
                            if now < e.0 {
                                (e.0, e.1, e.2) = (now, rest, ti);
                            }
                        }
                    }
                }
                let mut by: std::collections::BTreeMap<String, usize> = Default::default();
                let (mut all, mut through) = (0usize, 0usize);
                for e in rays.values().filter(|e| e.4) {
                    all += 1;
                    if e.1 - e.3 >= 0.01 {
                        through += 1;
                        let m = (cooked.vertices[tris[3 * e.2] as usize].tag & 0xffff) as usize;
                        *by.entry(cooked.material_names.get(m).cloned().unwrap_or_default()).or_default() += 1;
                    }
                }
                println!("through {id} {name} {turn:+} deg: {through} of {all} rays ({:.4}), dent {deepest:.2} m, {hidden} inner sheets hidden: {by:?}", through as f64 / all.max(1) as f64);
            }
        }
    }

    #[test]
    fn retired_ambient_dents_cannot_match_reused_ids() {
        use eo_player::damage::PLAYER_KEY;
        let regional = (2u64 << 32) | 17;
        let corridor = (1u64 << 63) | 17;
        let retired = crate::agents::ambient_vehicle_key;
        assert!(!retired((1u64 << 62) | PLAYER_KEY | 17));
        assert!(!retired(WORLD_KEY));
        let player = PLAYER_KEY | 17;
        let hit = DamageHit { point: [0.6, 0.5, 2.4], dir: [0.0, 0.0, -1.0], energy_j: 480.0, closing_mps: 1.1, other_kg: 1575.0, tick: 61, hits: 1, slide: [0.3, 0.0, 0.0], other: Some(regional) };
        let mut book = DamageBook::default();
        for key in [regional, corridor, player] {
            book.put(key, DamageRecord { hits: vec![hit], rev: 1, ..Default::default() });
        }
        let mut cars = DentCars::default();
        let stream = DentStream { models: vec![DentModel { model: 3, points: vec![[0.0; 3]; 5], wheels: Default::default(), cuts: [0, 0] }], ..Default::default() };
        let car = GpuAgent { model: 3, color: 0xff11_2233, ..Default::default() };
        let draws = [car; 3];
        let slots = [VehicleSlot { id: regional, index: 0 }, VehicleSlot { id: corridor, index: 1 }];
        let named = [(player, 0, 3)];
        cars.publish(&book);
        cars.find(&draws[..2], &slots, &draws[2..], &named);
        let first = cars.draws(&stream, &draws, [0.0; 3]);
        assert_eq!(first.iter().map(|d| d.agent).collect::<Vec<_>>(), [0, 1, 2]);

        cars.retire(retired);
        // The replacement fleet's same IDs and models must have no dent blocks.
        cars.find(&draws[..2], &slots, &draws[2..], &named);
        assert!(cars.draws(&stream, &draws[..2], [0.0; 3]).is_empty());
        let kept = cars.draws(&stream, &draws, [0.0; 3]);
        assert_eq!(kept.iter().map(|d| (d.key, d.agent)).collect::<Vec<_>>(), [(player, 2)]);
        for d in kept {
            let mark: DamageMark = bytemuck::cast([d.block[6], d.block[7], d.block[8], d.block[9]]);
            assert_eq!((mark.point, mark.paint), (hit.point, 0));
        }

        // Reuse the same ID, revision, pose, model and paint with a different scuff.
        book.retire_vehicles(retired);
        let fresh = DamageHit { point: [-0.5, 0.4, -2.2], ..hit };
        book.put(regional, DamageRecord { hits: vec![fresh], rev: 1, ..Default::default() });
        cars.publish(&book);
        cars.find(&draws[..2], &slots, &draws[2..], &named);
        let next = cars.draws(&stream, &draws, [0.0; 3]);
        assert_eq!(next.iter().map(|d| (d.key, d.agent)).collect::<Vec<_>>(), [(regional, 0), (player, 2)]);
        let b = next[0].block;
        let mark: DamageMark = bytemuck::cast([b[6], b[7], b[8], b[9]]);
        assert_eq!(mark.point, fresh.point);
        let kept = next[1].block;
        let scuff: DamageMark = bytemuck::cast([kept[6], kept[7], kept[8], kept[9]]);
        assert_eq!((scuff.point, scuff.paint), (hit.point, 0));

        // Removing a stale takeover and a hidden bystander shifts the player twice.
        let base = [car, GpuAgent { model: 1, ..car }, car];
        let slots = [VehicleSlot { id: regional, index: 0 }, VehicleSlot { id: corridor, index: 2 }];
        cars.find(&base, &slots, &[car], &named);
        let (rest, removed) = crate::agents::takeover::without_taken(
            &base, &slots, &std::collections::HashSet::from([regional]), &Default::default(),
        );
        cars.removed(&removed);
        let mut filtered = Vec::new();
        cars.filter(&rest, &mut filtered, |a| a.model != 1);
        filtered.push(car);
        let last = cars.draws(&stream, &filtered, [0.0; 3]);
        assert_eq!(last.iter().map(|d| (d.key, d.agent)).collect::<Vec<_>>(), [(player, 1)]);
    }

    /// A parked car joins the list after the others; one with a record is drawn with it, and one
    /// that is only watched is found and gets no dents.
    #[test]
    fn a_hit_parked_car_is_drawn_with_its_dents() {
        let parked = GpuAgent { model: 3, color: 0xff11_2233, pos: [4.0, 0.0, 9.0], ..Default::default() };
        let other = GpuAgent { pos: [9.0, 0.0, 9.0], ..parked };
        let id = crate::agents::parked_id(&parked);
        let hit = DamageHit { point: [0.6, 0.5, 2.4], dir: [0.0, 0.0, -1.0], energy_j: 480.0, closing_mps: 1.1, other_kg: 1575.0, tick: 61, hits: 1, slide: [0.3, 0.0, 0.0], other: None };
        let mut book = DamageBook::default();
        book.put(id, DamageRecord { hits: vec![hit], rev: 1, ..Default::default() });
        let stream = DentStream { models: vec![DentModel { model: 3, points: vec![[0.0; 3]; 5], wheels: Default::default(), cuts: [0, 0] }], ..Default::default() };
        let mut cars = DentCars::default();
        assert!(!cars.finding());
        cars.publish(&book);
        cars.watched = vec![crate::agents::parked_id(&other)];
        cars.find(&[other], &[VehicleSlot { id: 5, index: 0 }], &[], &[]);
        let list = [other, parked, other];
        cars.see([(id, 1, &parked), (crate::agents::parked_id(&other), 2, &other)].into_iter());
        assert_eq!(cars.found(), [(id, 1), (crate::agents::parked_id(&other), 2)]);
        assert_eq!(cars.draws(&stream, &list, [0.0; 3]).iter().map(|d| (d.key, d.agent)).collect::<Vec<_>>(), [(id, 1)]);
    }

    /// (CM11's marks) A car with an entry and no dent gets a block of its marks alone (no cage
    /// points: the vertex stage leaves it), each scuff with its slide and, once the car it was
    /// with is found drawn, that car's paint (the block made again then).
    #[test]
    fn scuffed_cars_carry_their_marks_and_the_other_cars_paint() {
        let hit = DamageHit { point: [0.6, 0.5, 2.4], dir: [0.0, 0.0, -1.0], energy_j: 480.0, closing_mps: 1.1, other_kg: 1575.0, tick: 61, hits: 1, slide: [0.3, 0.0, 0.0], other: Some(9) };
        let mut book = DamageBook::default();
        book.put(7, DamageRecord { mass_kg: 1575.0, hits: vec![hit], dents: vec![], rev: 1, touched: 61 });
        let stream = DentStream { models: vec![DentModel { model: 3, points: vec![[0.0; 3]; 5], wheels: Default::default(), cuts: [0, 0] }], ..Default::default() };
        let car = GpuAgent { model: 3, pos: [1.0, 0.0, 0.0], color: 0xff11_2233, ..Default::default() };
        let other = GpuAgent { model: 3, pos: [3.0, 0.0, 0.0], color: 0x80c0_1020, ..Default::default() };
        let mut cars = DentCars::default();
        cars.publish(&book);
        let mark = |block: &[[u32; 4]]| -> DamageMark { bytemuck::cast([block[6], block[7], block[8], block[9]]) };
        // the other car not drawn: no paint
        cars.find(&[car], &[VehicleSlot { id: 7, index: 0 }], &[], &[]);
        let (rev, alone) = {
            let draws = cars.draws(&stream, &[car], [0.0; 3]);
            assert_eq!(draws.len(), 1);
            let d = &draws[0];
            assert_eq!(d.block[0], [0, 1, 6, 0], "no cage points, one mark after the tyres");
            assert_eq!(d.block.len(), 6 + 4);
            (d.rev, mark(d.block))
        };
        assert_eq!((alone.kind, alone.point, alone.slide, alone.paint), (MARK_SCUFF, hit.point, hit.slide, 0));
        // drawn: its paint, and the block made again
        let slots = [VehicleSlot { id: 7, index: 0 }, VehicleSlot { id: 9, index: 1 }];
        cars.find(&[car, other], &slots, &[], &[]);
        let draws = cars.draws(&stream, &[car, other], [0.0; 3]);
        assert_eq!(draws.len(), 1, "car 9 has no record");
        assert_ne!(draws[0].rev, rev, "the block is written again");
        assert_eq!(mark(draws[0].block).paint, 0x01c0_1020, "car 9's sRGB bytes, bit 24 set");
    }
}
