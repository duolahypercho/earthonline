//! Daylight in a house a `fixed` floor plan stands in: one interior volume per storey over the
//! plan's own box, its portals on the windows the plan lined holes for and on open doors. An entry
//! recess in the front is outdoors: a storey it cuts into takes two, beside it and behind it.
//! A house farther off than the player can walk in gets one volume for all its storeys.
//! The panes themselves are the kit's near glass (eo-render kit.rs `lined_glass`).

use std::sync::Arc;

use eo_kit::house_plans::HousePlan;
use eo_render::enterable::{ExitWay, Interior, KitEntry};
use eo_render::room_base::{self, RoomSpec};
use eo_render::interior_volumes::{
    IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_PORTAL_LEFT, IV_PORTAL_RIGHT,
    InteriorVolume, MAX_INTERIOR_VOLUMES,
};
use glam::Vec3;

/// How far inside a wall face a volume starts.
const FADE_M: f64 = room_base::FADE_M;
/// Panes closer than this along a wall are one window.
const MULLION_M: f64 = 0.15;
/// Nearest houses given volumes at once, as far as the table has room.
const HOUSES: usize = 24;
/// Past this way in (m) a house's storeys share one volume, so the table holds more houses.
const NEAR_M: f64 = 24.0;
/// A front door facing the street at least this squarely opens the front (cosine).
const FACES_FRONT: f64 = 0.7;
/// The two volumes of a storey with a recess lie over each other by this much, in the wall beside
/// the recess (the thinnest a plan has), so that neither one's side fade shows in a room.
const LAP_M: f64 = 0.12;
/// A volume of the world's table this far from the eye may make room for a near house's.
const SPARE_M: f32 = 300.0;

/// An opening of one storey in one outer wall: its side bit, its span along the wall in the
/// volume's frame, and its sill and head (world y).
#[derive(Clone, Copy, Debug)]
struct Opening {
    side: u32,
    a: f64,
    b: f64,
    y0: f64,
    y1: f64,
}

impl Opening {
    fn area(&self) -> f64 {
        (self.b - self.a) * (self.y1 - self.y0)
    }
}

/// A doorway that stands open: its storey, the middle of it in the world's plan, the way out,
/// half its width, its threshold and its head.
#[derive(Clone, Copy, Debug)]
struct Way {
    level: usize,
    at: [f64; 2],
    out: [f64; 2],
    half_w: f64,
    y0: f64,
    y1: f64,
}

fn exit_way(x: &ExitWay) -> Way {
    Way { level: x.level, at: x.basis.origin, out: x.basis.n, half_w: x.half_w, y0: x.y0, y1: x.y1 }
}

/// The front door's doorway. None for one turned away from the street (in the side of an entry
/// recess): a side portal would open the house's whole side wall.
fn front_way(e: &KitEntry) -> Option<Way> {
    let pose = e.interior.plan_pose.as_ref()?;
    if e.normal[0] * pose.basis.n[0] + e.normal[1] * pose.basis.n[1] < FACES_FRONT {
        return None;
    }
    let off = |k: &usize| (pose.floors[*k] - e.sill).abs();
    let level = (0..pose.floors.len()).min_by(|a, b| off(a).total_cmp(&off(b)))?;
    Some(Way { level, at: e.leaf_mid, out: e.normal, half_w: e.leaf_half[0], y0: e.sill, y1: e.leaf_centre[1] + e.leaf_half[1] })
}

/// The entry recess, open to the street: its span along the front and how far back its leaf hangs,
/// in the plan pose's frame. None for a door in the front wall or turned away from the street.
fn recess(e: &KitEntry) -> Option<[f64; 3]> {
    let pose = e.interior.plan_pose.as_ref()?;
    let (d, n) = (&e.door, pose.basis.n);
    if d.basis.n[0] * n[0] + d.basis.n[1] * n[1] < FACES_FRONT {
        return None;
    }
    let w = (d.w0 + d.w1) / 2.0;
    let [a, b] = [d.recess_s0, d.recess_s1].map(|s| {
        let (x, z) = d.basis.at(s, w);
        in_frame(&pose.basis, [x, z])
    });
    Some([a[0].min(b[0]), a[0].max(b[0]), (a[1] + b[1]) / 2.0])
}

/// A place in the world's plan along (s) and out from (w) a frame's wall.
fn in_frame(bs: &eo_kit::frame::Basis, p: [f64; 2]) -> [f64; 2] {
    let (dx, dz) = (p[0] - bs.origin[0], p[1] - bs.origin[1]);
    [dx * bs.u[0] + dz * bs.u[1], dx * bs.n[0] + dz * bs.n[1]]
}

/// The boxes (s from, s to, front w) that cover a storey of `s0..s1` from its front at `w1` back:
/// one, or where `recess` cuts into it and no room of the storey stands there, the part of the
/// house on each side of it and the part behind it. The side parts start at the rooms' faces.
fn boxes(rooms: &[[f64; 4]], recess: Option<[f64; 3]>, [s0, s1, w1]: [f64; 3]) -> Vec<[f64; 3]> {
    let whole = vec![[s0, s1, w1]];
    let Some([r0, r1, leaf]) = recess.filter(|r| r[2] < w1 - LAP_M) else { return whole };
    let (mid, half_way) = ((r0 + r1) / 2.0, (w1 + leaf) / 2.0);
    if rooms.iter().any(|r| r[0] < mid && r[1] > mid && r[2] < half_way && r[3] > half_way) {
        return whole;
    }
    // the rooms beside it: those that reach nearer to the street than its leaf
    let beside = || rooms.iter().filter(|r| r[3] > leaf + LAP_M);
    let left = beside().filter(|r| r[1] <= mid).map(|r| r[1]).reduce(f64::max);
    let right = beside().filter(|r| r[0] >= mid).map(|r| r[0]).reduce(f64::min);
    let mut out = vec![];
    out.extend(left.map(|x| [s0, x + LAP_M, w1]));
    out.extend(right.map(|x| [x - LAP_M, s1, w1]));
    out.push([left.unwrap_or(s0), right.unwrap_or(s1), leaf]);
    out
}

/// One volume's share of a house: its heights, its openings, how deep its daylight reaches and
/// the boxes it stands in.
struct Storey {
    floor: f64,
    top: f64,
    open: Vec<Opening>,
    reach: f64,
    boxes: Vec<[f64; 3]>,
}

/// Panes side by side in one wall, joined into windows.
fn joined(mut open: Vec<Opening>) -> Vec<Opening> {
    open.sort_by(|p, q| p.side.cmp(&q.side).then(p.a.total_cmp(&q.a)));
    let mut out: Vec<Opening> = vec![];
    for o in open {
        match out.iter_mut().find(|w| w.side == o.side && o.a <= w.b + MULLION_M && o.y0 < w.y1 && o.y1 > w.y0) {
            Some(w) => (w.b, w.y0, w.y1) = (w.b.max(o.b), w.y0.min(o.y0), w.y1.max(o.y1)),
            None => out.push(o),
        }
    }
    out
}

/// The house's windows and open doors as the light's aimed rays take them (`--room-window-rays`):
/// each where its panes stand, a bay's three sides apart, facing the room.
fn window_openings(inner: &Interior, hp: &HousePlan, ways: &[Way]) -> Vec<eo_render::room_window_rays::Opening> {
    let Some(pose) = inner.plan_pose.as_ref().filter(|_| hp.fixed) else { return vec![] };
    let bs = pose.basis;
    let (s0, s1) = (pose.shift, pose.shift + hp.front_width_m);
    let corners = [(s0, 0.0), (s1, 0.0), (s0, -hp.depth_m), (s1, -hp.depth_m)].map(|(s, w)| {
        let (x, z) = bs.at(s, w);
        [x, z]
    });
    // (across the plan's front or along its depth, which way the room lies, its span, its plane, sill, head)
    let mut all: Vec<(bool, f64, f64, f64, f64, f64, f64)> = vec![];
    let across = |p: &&eo_render::enterable::BasisBox| p.s1 - p.s0 >= p.w1 - p.w0;
    for p in &inner.panes {
        let (s, w) = ((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
        let (wide, room, a, b, plane) = if across(&p) {
            (true, if w > -hp.depth_m / 2.0 { -1.0 } else { 1.0 }, p.s0, p.s1, w)
        } else {
            // a bay's cheek looks to the middle of the bay, a side window to the middle of the house
            let bay = inner.panes.iter().filter(across).filter(|q| w > -1.0 && (q.w0 + q.w1) / 2.0 > w).map(|q| (q.s0 + q.s1) / 2.0);
            let to = bay.min_by(|x, y| (x - s).abs().total_cmp(&(y - s).abs())).unwrap_or((s0 + s1) / 2.0);
            (false, if to > s { 1.0 } else { -1.0 }, p.w0, p.w1, s)
        };
        let same = |o: &&mut (bool, f64, f64, f64, f64, f64, f64)| {
            o.0 == wide && o.1 == room && (o.4 - plane).abs() < 0.05 && a <= o.3 + MULLION_M && b >= o.2 - MULLION_M && p.y0 < o.6 && p.y1 > o.5
        };
        match all.iter_mut().find(same) {
            Some(o) => (o.2, o.3, o.5, o.6) = (o.2.min(a), o.3.max(b), o.5.min(p.y0), o.6.max(p.y1)),
            None => all.push((wide, room, a, b, plane, p.y0, p.y1)),
        }
    }
    let mut out: Vec<_> = all
        .into_iter()
        .map(|(wide, room, a, b, plane, y0, y1)| {
            let mid = (a + b) / 2.0;
            let (x, z) = if wide { bs.at(mid, plane) } else { bs.at(plane, mid) };
            let to = if wide { bs.n } else { bs.u };
            eo_render::room_window_rays::opening([x, (y0 + y1) / 2.0, z], (b - a) / 2.0, (y1 - y0) / 2.0, [to[0] * room, to[1] * room], &corners)
        })
        .collect();
    out.extend(ways.iter().map(|x| {
        eo_render::room_window_rays::opening([x.at[0], (x.y0 + x.y1) / 2.0, x.at[1]], x.half_w, (x.y1 - x.y0) / 2.0, [-x.out[0], -x.out[1]], &corners)
    }));
    out
}

/// The volumes of one house, a storey each (two or three where the entry `recess` cuts into it),
/// or with `whole` one storey for all of them; none without a `fixed` plan. A volume holds one
/// sized portal (on the front: the largest opening there) and opens each other side with a window
/// or an open door whole, all to the depth of the tallest head above its storey's floor.
fn volumes(inner: &Interior, hp: &HousePlan, ways: &[Way], recess: Option<[f64; 3]>, whole: bool) -> Vec<InteriorVolume> {
    let Some(pose) = inner.plan_pose.as_ref().filter(|_| hp.fixed) else { return vec![] };
    let bs = pose.basis;
    // inside the wall, so the facade's frames and panes keep the light outdoors
    let inset = (hp.exterior_wall_m - FADE_M).max(0.0);
    let (s0, s1, w1) = (pose.shift + inset, pose.shift + hp.front_width_m - inset, -inset);
    let depth = hp.depth_m - 2.0 * inset;
    let (mid_s, mid_w) = (pose.shift + hp.front_width_m / 2.0, -hp.depth_m / 2.0);
    // a span along the side's wall: from s0 on the front and back, from the front on the sides
    let along = |side: u32, a: f64, b: f64| {
        if side & (IV_PORTAL_FRONT | IV_PORTAL_BACK) != 0 { (a - s0, b - s0) } else { (w1 - b, w1 - a) }
    };
    let mut storeys: Vec<Storey> = (0..pose.floors.len())
        .map(|k| {
            let floor = pose.floors[k];
            let next = pose.floors.get(k + 1).copied();
            let ceil = inner.ceilings.get(k).map(|c| c.0).or(next.map(|n| n - 0.2)).unwrap_or(floor + 2.7);
            let top = next.map_or(ceil + 0.1, |n| (ceil + 0.1).min(n - 0.1));
            let mut open: Vec<Opening> = inner
                .panes
                .iter()
                .filter(|p| (floor..ceil).contains(&((p.y0 + p.y1) / 2.0)))
                .map(|p| {
                    let (side, a, b) = if p.s1 - p.s0 >= p.w1 - p.w0 {
                        (if (p.w0 + p.w1) / 2.0 > mid_w { IV_PORTAL_FRONT } else { IV_PORTAL_BACK }, p.s0, p.s1)
                    } else {
                        (if (p.s0 + p.s1) / 2.0 > mid_s { IV_PORTAL_RIGHT } else { IV_PORTAL_LEFT }, p.w0, p.w1)
                    };
                    let (a, b) = along(side, a, b);
                    Opening { side, a, b, y0: p.y0, y1: p.y1 }
                })
                .collect();
            for x in ways.iter().filter(|x| x.level == k) {
                let x_n = x.out[0] * bs.n[0] + x.out[1] * bs.n[1];
                let x_u = x.out[0] * bs.u[0] + x.out[1] * bs.u[1];
                let [s, w] = in_frame(&bs, x.at);
                let (side, c) = if x_n.abs() >= x_u.abs() {
                    (if x_n > 0.0 { IV_PORTAL_FRONT } else { IV_PORTAL_BACK }, s)
                } else {
                    (if x_u > 0.0 { IV_PORTAL_RIGHT } else { IV_PORTAL_LEFT }, w)
                };
                let (a, b) = along(side, c - x.half_w, c + x.half_w);
                open.push(Opening { side, a, b, y0: x.y0, y1: x.y1 });
            }
            let open = joined(open);
            let reach = open.iter().map(|o| o.y1 - floor).fold(0.0, f64::max);
            let rooms: Vec<[f64; 4]> = inner.rooms.iter().filter(|r| r.storey == k).map(|r| r.rect).collect();
            Storey { floor, top, open, reach, boxes: boxes(&rooms, recess, [s0, s1, w1]) }
        })
        .collect();
    if whole {
        let all = storeys.into_iter().reduce(|mut a, b| {
            (a.top, a.reach) = (b.top, a.reach.max(b.reach));
            a.open.extend(b.open);
            if b.boxes.len() > a.boxes.len() {
                a.boxes = b.boxes;
            }
            a
        });
        storeys = all.into_iter().collect();
    }
    let walls: Vec<Vec<[f64; 3]>> = inner
        .panes
        .iter()
        .map(box_points)
        .chain(ways.iter().map(|x| {
            let t = [-x.out[1] * x.half_w, x.out[0] * x.half_w];
            [(-1.0, x.y0), (1.0, x.y0), (-1.0, x.y1), (1.0, x.y1)].map(|(a, y)| [x.at[0] + t[0] * a, y, x.at[1] + t[1] * a]).to_vec()
        }))
        .collect();
    let walls = &walls;
    storeys
        .into_iter()
        .flat_map(|Storey { floor, top, open, reach, boxes }| {
            let spec = move |[a, b, w]: [f64; 3]| {
                let (ox, oz) = bs.at(a, w);
                RoomSpec {
                    origin: [ox, oz],
                    across: [bs.u[0], bs.u[1]],
                    back: [-bs.n[0], -bs.n[1]],
                    size: [b - a, depth - (w1 - w)],
                    floor,
                    top,
                    ..RoomSpec::default()
                }
            };
            // every part mirrors the same storey, so no edge shows in a reflection
            let probe = spec([s0, s1, w1]).volume(None);
            boxes.into_iter().filter_map(move |part @ [a, b, _]| {
                // the front's openings are the part's they stand in, a side's the part's at that
                // side; the back's light every part alike
                let here = |o: &&Opening| match o.side {
                    IV_PORTAL_FRONT => (a - s0..=b - s0).contains(&((o.a + o.b) / 2.0)),
                    IV_PORTAL_LEFT => a <= s0,
                    IV_PORTAL_RIGHT => b >= s1,
                    _ => true,
                };
                let sides = open.iter().filter(here).fold(0, |m, o| m | o.side);
                let front = open.iter().filter(here).filter(|o| o.side == IV_PORTAL_FRONT).max_by(|p, q| p.area().total_cmp(&q.area()));
                let (u0, u1) = front.map_or((0.0, 0.0), |o| ((o.a + s0 - a).max(0.0), (o.b + s0 - a).min(b - a)));
                let mirrored = probe.map(|p| {
                    let ([x0, y0, z0, _], [x1, y1, z1, _]) = (p.probe_box_min, p.probe_box_max);
                    ([x0, y0, z0], [x1, y1, z1])
                })?;
                // (`--room-sun-patch`) the spans from the panes and open doors themselves
                let cut = spec(part).with_openings(&walls);
                RoomSpec { open: sides, doorway: [u0, u1], reach, spans: cut.spans, heights: cut.heights, ..spec(part) }.volume(Some(mirrored))
            })
        })
        .collect()
}

/// A wall box's corner points in the world.
pub(crate) fn box_points(p: &eo_render::enterable::BasisBox) -> Vec<[f64; 3]> {
    [(p.s0, p.w0, p.y0), (p.s1, p.w0, p.y1), (p.s0, p.w1, p.y0), (p.s1, p.w1, p.y1)]
        .map(|(s, w, y)| {
            let (x, z) = p.basis.at(s, w);
            [x, y, z]
        })
        .to_vec()
}

/// `base` and after it the `houses`' volumes, nearest first and each house whole or not at all.
/// Where the table is full, the volumes of `base` farthest from `eye` give way.
fn with_houses(base: &[InteriorVolume], houses: impl Iterator<Item = Vec<InteriorVolume>>, eye: Vec3) -> Vec<InteriorVolume> {
    let away = |v: &InteriorVolume| {
        let [x, z] = v.world_to_local([eye.x, eye.z]);
        let [.., w, d] = v.origin_extent;
        (-x).max(x - w).max(0.0).hypot((-z).max(z - d).max(0.0))
    };
    let mut spare: Vec<(f32, usize)> = base.iter().map(away).zip(0..).filter(|s| s.0 > SPARE_M).collect();
    spare.sort_by(|a, b| b.0.total_cmp(&a.0));
    let room = (MAX_INTERIOR_VOLUMES + spare.len()).saturating_sub(base.len());
    let mut added: Vec<InteriorVolume> = vec![];
    for house in houses {
        if added.len() + house.len() <= room {
            added.extend(house);
        }
    }
    spare.truncate((base.len() + added.len()).saturating_sub(MAX_INTERIOR_VOLUMES));
    let mut table: Vec<InteriorVolume> = base.iter().enumerate().filter(|(i, _)| !spare.iter().any(|s| s.1 == *i)).map(|(_, v)| *v).collect();
    table.extend(added);
    table
}

/// (`--interior-light`) An open house without a fixed plan: rooms over its walls' outline, open
/// where its windows are.
fn open_house(e: &KitEntry) -> Vec<InteriorVolume> {
    let bs = e.door.basis;
    let d = &e.door;
    let inner = &e.interior;
    let storeys = inner.floors.iter().zip(&inner.ceilings).map(|(f, c)| [f.0, c.0 + 0.1]).collect();
    let floors = inner.floors.iter().map(|f| f.1.concat()).collect();
    // (a plan that is not `fixed` lines no panes: its window openings are its windows)
    let panes = inner
        .panes
        .iter()
        .chain(&inner.windows)
        .map(|p| {
            let (s, w) = ((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
            let (x, z) = p.basis.at(s, w);
            let half_w = (p.s1 - p.s0).max(p.w1 - p.w0) / 2.0;
            ([x, (p.y0 + p.y1) / 2.0, z], [half_w, (p.y1 - p.y0) / 2.0])
        })
        .collect();
    room_base::footprint(&room_base::Footprint {
        origin: bs.origin,
        u: bs.u,
        n: bs.n,
        ring: e.ring.clone(),
        recess: Some([d.recess_s0, d.recess_s1, (d.w0 + d.w1) / 2.0]).filter(|r| r[1] - r[0] > 0.5),
        storeys,
        floors,
        rooms: inner.rooms.iter().filter(|r| r.kind != "patio" && r.kind != "lightwell").map(|r| (r.storey, r.rect)).collect(),
        sill: e.sill,
        panes,
    })
}

/// The world's volumes with the near planned houses' after them.
pub struct HouseVolumes {
    base: Vec<InteriorVolume>,
    last: Vec<InteriorVolume>,
    /// The exit doors that stand open (building, the plan part that moves the leaf).
    exits: Vec<(u32, String)>,
    /// The buildings whose front door stands open.
    fronts: Vec<u32>,
    /// (`--room-window-rays`) Windows of the homes that are no floor plan's.
    pub fixed: Vec<eo_render::room_window_rays::Opening>,
}

impl HouseVolumes {
    /// `base` is the table uploaded at load.
    pub fn new(base: Vec<InteriorVolume>) -> Self {
        Self { last: base.clone(), base, exits: vec![], fronts: vec![], fixed: vec![] }
    }

    /// The doors that stand open now; `update` lets light in through them.
    pub fn set_open(&mut self, exits: Vec<(u32, String)>, fronts: Vec<u32>) {
        (self.exits, self.fronts) = (exits, fronts);
    }

    /// The table to upload, when the near houses (with their distances) changed it.
    pub fn update(&mut self, houses: &[(Arc<KitEntry>, f64)], open_houses: &[Arc<KitEntry>], eye: Vec3, exit_open: impl Fn(u32, usize) -> bool) -> Option<Vec<InteriorVolume>> {
        let mut near: Vec<&(Arc<KitEntry>, f64)> = houses.iter().collect();
        near.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.building.cmp(&b.0.building)));
        let furnished = eo_render::enterable::furnished_building();
        let mut openings = vec![];
        let houses = near.into_iter().filter(|(e, _)| Some(e.building) != furnished).take(HOUSES).filter_map(|(e, d)| {
            let hp = eo_kit::house_plans::all().iter().find(|p| Some(p.id.as_str()) == e.interior.template)?;
            let open = |i: usize, x: &ExitWay| exit_open(e.building, i) || self.exits.iter().any(|o| o.0 == e.building && o.1 == x.part);
            let mut ways: Vec<Way> = e.interior.exits.iter().enumerate().filter(|(i, x)| open(*i, *x)).map(|(_, x)| exit_way(x)).collect();
            ways.extend(front_way(e).filter(|_| self.fronts.contains(&e.building)));
            if *d <= NEAR_M {
                openings.extend(window_openings(&e.interior, hp, &ways));
            }
            Some(volumes(&e.interior, hp, &ways, recess(e), *d > NEAR_M))
        });
        let table = if room_base::asked() {
            let mut rooms = room_base::rooms_of(&self.base);
            rooms.extend(houses);
            rooms.extend(open_houses.iter().map(|e| open_house(e)));
            rooms.extend(room_base::moving());
            room_base::nearest(&rooms, eye.to_array(), &self.last)
        } else {
            with_houses(&self.base, houses, eye)
        };
        openings.extend_from_slice(&self.fixed);
        // the table holds a few: the nearest to the eye
        let far = |o: &eo_render::room_window_rays::Opening| Vec3::new(o[0][0], o[0][1], o[0][2]).distance_squared(eye);
        openings.sort_by(|a, b| far(a).total_cmp(&far(b)));
        eo_render::room_window_rays::set(openings);
        (table != self.last).then(|| {
            self.last.clone_from(&table);
            table
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_render::enterable::{BasisBox, PlanPose};
    use eo_render::interior_volumes::IV_SEAL_SKY;

    fn plan(fixed: bool) -> HousePlan {
        serde_json::from_str(&format!(
            r#"{{"id":"t","archetype":"x","storeys":1,"front_width_m":6,"depth_m":9,"exterior_wall_m":0.2,"fixed":{fixed},
                "levels":[{{"height_m":2.7,"rooms":[]}}]}}"#
        ))
        .expect("plan")
    }

    fn house(mirror: bool, panes: &[[f64; 4]]) -> Interior {
        let basis = eo_kit::frame::Basis { origin: [10.0, 20.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        Interior {
            plan_pose: Some(PlanPose { basis, shift: 1.0, mirror, width: 6.0, floors: vec![3.0] }),
            panes: panes.iter().map(|&[s0, s1, w0, w1]| BasisBox { basis, s0, s1, y0: 4.0, y1: 5.2, w0, w1 }).collect(),
            ..Interior::default()
        }
    }

    /// Each opening stands where its panes do and faces the room: the front window of two panes, the
    /// back one, a side one, and a bay's cheek that looks into the bay, not to the house's middle.
    #[test]
    fn window_openings_face_the_room() {
        // plan s 1..7 and w 0..-9; world x = 10 + s, z = 20 + w
        let panes = [[2.0, 2.6, 0.45, 0.47], [2.65, 3.3, 0.45, 0.47], [4.5, 5.0, -8.95, -8.93], [1.03, 1.05, -4.0, -3.0], [3.38, 3.4, 0.05, 0.4]];
        let door = Way { level: 0, at: [16.0, 20.0], out: [0.0, 1.0], half_w: 0.45, y0: 3.0, y1: 5.0 };
        let open = window_openings(&house(false, &panes), &plan(true), &[door]);
        // (middle x, z, half width, half height, the way to the room)
        let seen: Vec<[f32; 6]> = open.iter().map(|[a, b]| {
            let w = b[0].hypot(b[1]);
            [a[0], a[2], w, a[3], b[1] / w, -b[0] / w]
        }).collect();
        let want = [
            [12.65, 20.46, 0.65, 0.6, 0.0, -1.0], [14.75, 11.06, 0.25, 0.6, 0.0, 1.0], [11.04, 16.5, 0.5, 0.6, 1.0, 0.0],
            [13.39, 20.225, 0.175, 0.6, -1.0, 0.0], [16.0, 20.0, 0.45, 1.0, 0.0, -1.0],
        ];
        assert_eq!(seen.len(), want.len());
        for (s, w) in seen.iter().zip(&want) {
            assert!(s.iter().zip(w).all(|(a, b)| (a - b).abs() < 1e-4), "{s:?} {w:?}");
        }
        // the home reaches from its left wall to its right one about the front window
        let [_, b] = open[0];
        assert!((b[3] - b[2] - 6.0).abs() < 1e-4 && b[2] < 0.0 && b[3] > 0.0, "{b:?}");
        assert!(window_openings(&house(false, &panes), &plan(false), &[]).is_empty());
    }

    #[test]
    fn portals_sit_on_the_panes_plain_and_mirrored() {
        // two panes of one front window, a smaller front window, one in the left side wall
        let panes = [[2.0, 2.6, -0.05, -0.03], [2.65, 3.3, -0.05, -0.03], [4.5, 5.0, -0.05, -0.03], [1.03, 1.05, -4.0, -3.0]];
        for mirror in [false, true] {
            let v = volumes(&house(mirror, &panes), &plan(true), &[], None, false);
            assert_eq!(v.len(), 1);
            let [u0, u1, sides, reach] = v[0].portal_rect;
            // the volume starts 0.15 m in from the plan's side at s = 1
            assert!((u0 - 0.85).abs() < 1e-5 && (u1 - 2.15).abs() < 1e-5, "{u0} {u1}");
            assert_eq!(sides as u32, IV_PORTAL_FRONT | IV_PORTAL_LEFT);
            assert!((reach - 2.2).abs() < 1e-5);
        }
    }

    /// A house with an entry recess 1.5 m wide and 3 m deep at its left: a room beside it from the
    /// front back, an entry behind its leaf and a room over the whole width at the back.
    fn recessed(mirror: bool) -> (Interior, [f64; 3]) {
        let over = |x: [f64; 2]| if mirror { [8.0 - x[1], 8.0 - x[0]] } else { x };
        let room = |x: [f64; 2], w: [f64; 2]| {
            let [a, b] = over(x);
            eo_render::enterable::PlanRoom {
                storey: 0,
                id: "r".into(),
                kind: "living".into(),
                rect: [a, b, w[0], w[1]],
                floor_y: 3.0,
                ceiling_y: 5.6,
                floor_mat: eo_render::enterable::FloorMaterial::OakHardwood,
                wall_rgb: 0,
                ceiling_rgb: 0,
                trim_rgb: 0,
                trim_height_m: 0.0,
            }
        };
        let [a, b] = over([3.5, 6.0]);
        let mut inner = house(mirror, &[[a, b, -0.05, -0.03], [4.0, 5.0, -8.95, -8.93]]);
        inner.rooms = vec![room([2.82, 6.8], [-5.0, -0.2]), room([1.2, 2.7], [-5.0, -3.12]), room([1.2, 6.8], [-8.8, -5.12])];
        let [r0, r1] = over([1.2, 2.7]);
        (inner, [r0, r1, -3.0])
    }

    /// The recess is outdoors, every room is indoors to its walls, and no edge between the two
    /// volumes shows: a room that spans both has one weight across it.
    #[test]
    fn the_entry_recess_stays_outdoors_and_the_rooms_keep_one_light() {
        for mirror in [false, true] {
            let (inner, recess) = recessed(mirror);
            let v = volumes(&inner, &plan(true), &[], Some(recess), false);
            assert_eq!(v.len(), 2);
            let one = volumes(&inner, &plan(true), &[], None, false);
            // plan-frame s and w to the world of `house`: s along +x from 10, w along +z from 20
            let at = |s: f64, w: f64| [(10.0 + if mirror { 8.0 - s } else { s }) as f32, 4.5, (20.0 + w) as f32];
            let weight = |v: &[InteriorVolume], s: f64, w: f64| v.iter().map(|x| x.eval_weight(at(s, w))).fold(0.0, f32::max);
            // on the steps, at the leaf's outer face, and 5 cm off the wall beside the steps
            for (s, w) in [(1.9, -0.5), (1.9, -2.9), (1.25, -1.5), (2.65, -1.5)] {
                assert_eq!(weight(&v, s, w), 0.0, "{mirror} {s} {w}");
                assert!(weight(&one, s, w) > 0.3, "one box takes the recess in");
            }
            // 5 cm off the walls of the room beside it, of the entry and inside the leaf
            for (s, w) in [(2.87, -4.0), (4.0, -4.95), (6.75, -4.0), (1.25, -4.0), (2.65, -4.9), (1.9, -3.17)] {
                assert!(weight(&v, s, w) > 0.99, "{mirror} {s} {w}: {}", weight(&v, s, w));
            }
            // the back room, across the edge of the two, as one box lights it; the same mirrored room
            for i in 0..=54 {
                let s = 1.25 + 0.1 * f64::from(i);
                assert!((weight(&v, s, -7.5) - weight(&one, s, -7.5)).abs() < 1e-6, "{mirror} {s}");
            }
            assert!(v.iter().all(|x| x.probe_box_min == one[0].probe_box_min && x.probe_box_max == one[0].probe_box_max));
            // the front window lights the part it stands in alone, an open front door the other
            let fronts = |v: &[InteriorVolume]| v.iter().map(|x| x.portal_rect[2] as u32 & IV_PORTAL_FRONT != 0).collect::<Vec<_>>();
            assert_eq!(fronts(&v), [true, false]);
            let door = at(1.95, -3.0);
            let door = Way { level: 0, at: [f64::from(door[0]), f64::from(door[2])], out: [0.0, 1.0], half_w: 0.45, y0: 3.0, y1: 5.03 };
            assert_eq!(fronts(&volumes(&inner, &plan(true), &[door], Some(recess), false)), [true, true]);
        }
        // a storey with a room over the recess, and a door in the front wall, keep one box
        let (mut inner, recess) = recessed(false);
        assert_eq!(volumes(&inner, &plan(true), &[], Some([recess[0], recess[1], -0.05]), false).len(), 1);
        inner.rooms.push(eo_render::enterable::PlanRoom { rect: [1.2, 2.7, -3.0, -0.2], ..inner.rooms[0].clone() });
        assert_eq!(volumes(&inner, &plan(true), &[], Some(recess), false).len(), 1);
    }

    #[test]
    fn far_volumes_make_room_for_near_houses_and_a_house_enters_whole() {
        let at = |x: f64| InteriorVolume::from_basis([x, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0], 0.0, 3.0, IV_SEAL_SKY).expect("volume");
        let base: Vec<_> = (0..31).map(|i| at(1000.0 * f64::from(i))).collect();
        let house = |x: f64| vec![at(x), at(x + 6.0)];
        let t = with_houses(&base, [house(20.0), house(40.0)].into_iter(), Vec3::ZERO);
        assert_eq!(t.len(), MAX_INTERIOR_VOLUMES);
        // the three farthest went, the near one and the order stayed
        assert!(t[..28] == base[..28] && t[28..30] == house(20.0) && t[30..] == house(40.0));
        // nothing far to drop: no half house
        let near: Vec<_> = (0..31).map(|i| at(7.0 * f64::from(i))).collect();
        assert_eq!(with_houses(&near, [house(20.0)].into_iter(), Vec3::ZERO), near);
        assert_eq!(with_houses(&base[..2], [house(20.0)].into_iter(), Vec3::ZERO).len(), 4);
    }

    #[test]
    fn a_wall_without_windows_gives_no_portal_and_no_fixed_plan_no_volume() {
        let v = volumes(&house(false, &[]), &plan(true), &[], None, false);
        assert_eq!(v[0].portal_rect, [0.0; 4]);
        assert!(volumes(&house(false, &[]), &plan(false), &[], None, false).is_empty());
        assert!(volumes(&Interior::default(), &plan(true), &[], None, false).is_empty());
    }

    #[test]
    fn an_open_door_opens_its_side_and_a_far_house_takes_one_volume() {
        // a back door 0.9 m wide in the middle of the back wall of the upper of two storeys
        let mut inner = house(false, &[[2.0, 2.6, -0.05, -0.03]]);
        inner.plan_pose.as_mut().expect("pose").floors = vec![3.0, 6.0];
        let back = Way { level: 1, at: [14.0, 11.0], out: [0.0, -1.0], half_w: 0.45, y0: 6.0, y1: 8.1 };
        let v = volumes(&inner, &plan(true), &[back], None, false);
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].portal_rect[2] as u32, v[1].portal_rect[2] as u32), (IV_PORTAL_FRONT, IV_PORTAL_BACK));
        let w = volumes(&inner, &plan(true), &[back], None, true);
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].portal_rect[2] as u32, IV_PORTAL_FRONT | IV_PORTAL_BACK);
        assert_eq!([w[0].y_bounds_flags[0], w[0].y_bounds_flags[1]], [v[0].y_bounds_flags[0], v[1].y_bounds_flags[1]]);
        // the deeper of the two storeys' reaches
        assert_eq!(w[0].portal_rect[3], v[0].portal_rect[3].max(v[1].portal_rect[3]));
    }
}
