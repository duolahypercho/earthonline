//! `--interior-light` (off; `--no-interior-light`): one light for every interior, the walk-in
//! stucco home's. It brings each of the room's light rules (a rule's own `--no-` form still refuses
//! it), and it is the one way an interior is made: a `RoomSpec` of plain geometry and openings
//! becomes the volume, its flags, its probe box and so its camera meter share, and the lamps that
//! stand in such a room shine their candela on the daylight's lux scale. Nothing is set per house.
//! With the switch off each interior keeps its own volume and lamps, byte for byte.
//! How to add an interior: Docs/INTERIORS.md.

use crate::facade::{given_switch, last_switch};
use crate::interior_volumes::{
    IV_DEPTH_HAZE, IV_MICRO_AO, IV_PARALLAX_PROBE, IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_PORTAL_LEFT, IV_PORTAL_RIGHT,
    IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume, MAX_INTERIOR_VOLUMES,
};
use crate::shop_lights::{GpuShopLight, in_true_lux};

pub const SWITCHES: [&str; 2] = ["--interior-light", "--no-interior-light"];

/// A volume the base made (a bit the shaders do not read): its lamps go on the lux scale.
pub const IV_ROOM_BASE: u32 = 1 << 6;
/// The side fade, the engine's least: how far inside a wall's face a volume starts.
pub const FADE_M: f64 = 0.05;
/// The fixed light on faces no ray reached, and on people, props and panes (the traced rays take
/// none of it): the stucco home's where daylight comes in, and the least the engine authors where
/// none does (station platforms).
pub const FILL_DAYLIT: f32 = 0.04;
pub const FILL_CLOSED: f32 = 0.01;
/// A held room counts as this much nearer, so two rooms at the table's edge do not swap.
const HELD_SHARE: f32 = 0.85;
const HELD_M: f32 = 1.0;
/// A wall thickness for a house whose plan gives none here (m).
const WALL_M: f64 = 0.15;
/// The parts of one house's floor lie over each other by this much.
const LAP_M: f64 = 0.12;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether `args` ask for the base.
pub fn requested(args: &[String]) -> bool {
    last_switch(args, SWITCHES[0], SWITCHES[1])
}

/// Whether `args` ask for one of the rules the base brings: its own switch decides where given,
/// else the base does.
pub fn part(args: &[String], on: &str, off: &str) -> bool {
    given_switch(args, on, off).unwrap_or_else(|| requested(args))
}

/// Whether this run asked for the base.
pub fn asked() -> bool {
    requested(crate::rt_gi::process_args())
}

/// Where the station's vertices have their baked light.
const STATION_BAKE: &str = "            s = st_s;\n            n_light = n;\n            st_unified = true;\n";
/// Where the fragment's light is gathered.
const LIT: &str = "    let lit = look_light(s, m, v, in.world, n_light, in.object);";

/// draw.wgsl with the base's switch `on`: the station's baked light and the Beaver Street house's
/// baked window, lamp, wall and porch light give way to the lamps and the rays.
pub(crate) fn draw(body: String, on: bool) -> String {
    if !on {
        return body;
    }
    let mut s = body;
    // (a build without the station or the rooms' rule has neither line's use)
    if s.contains(STATION_BAKE) {
        s = s.replacen(STATION_BAKE, &format!("            iv_baked_irr = vec3<f32>(0.0); // (`--interior-light`)\n{STATION_BAKE}"), 1);
    }
    assert!(s.contains(LIT), "--interior-light: draw.wgsl has no light call");
    s.replacen(LIT, &format!("    if (ivf_room()) {{ // (`--interior-light`) no baked light in a room
        measured_room = false;
        room_enclosure = 0.0;
        room_daylight = 0.0;
        room_diffuse = vec3<f32>(0.0);
        surface_fixture = vec3<f32>(0.0);
        measured_wall = 0.0;
        measured_front = 0.0;
        porch_measured = 0.0;
    }}
{LIT}"), 1)
}

/// Under the base no interior has a meter of its own: the camera's `--room-exposure` and its
/// doorway rule expose every one. Where those cannot act (another camera, or one of them refused)
/// the old meters stay, so nothing is left unexposed.
pub fn one_meter() -> bool {
    asked() && crate::natural_sky::room_exposure() > 0.0 && crate::indoor_meter::on() && crate::look::shader_features().hyper_tonemap
}

/// One box of a room, as plain data. A room of several boxes or storeys is several specs
/// (`volumes`). Local frame: `x` along `across` from `origin`, `z` along `back`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RoomSpec {
    pub origin: [f64; 2],
    pub across: [f64; 2],
    pub back: [f64; 2],
    pub size: [f64; 2],
    pub floor: f64,
    pub top: f64,
    /// The sides with windows or open doors (`IV_PORTAL_*`).
    pub open: u32,
    /// The span of the front's opening along `across` (m).
    pub doorway: [f64; 2],
    /// The tallest head of an opening above the floor (m).
    pub reach: f64,
    /// No daylight at all: under the ground. The sun is sealed out too.
    pub closed: bool,
    /// The share of the roof that is glass (0: a solid roof).
    pub glass_roof: f64,
    /// The indoor air's tint and density per metre.
    pub haze: Option<([f32; 3], f32)>,
    /// Its lamps are tubes (their highlight is a line).
    pub tubes: bool,
}

impl RoomSpec {
    /// The box's volume; `probe` is the reflection box its parts share (none: its own bounds).
    pub fn volume(&self, probe: Option<([f32; 3], [f32; 3])>) -> Option<InteriorVolume> {
        self.marked(probe, asked())
    }

    fn marked(&self, probe: Option<([f32; 3], [f32; 3])>, mark: bool) -> Option<InteriorVolume> {
        let mut flags = IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE;
        for (on, bit) in [(self.closed, IV_SEAL_SUN), (self.tubes, IV_TUBE_SPEC), (self.haze.is_some(), IV_DEPTH_HAZE), (mark, IV_ROOM_BASE)] {
            if on {
                flags |= bit;
            }
        }
        let glazed = self.glass_roof > 0.0;
        if glazed {
            flags |= IV_SEAL_SUN;
        }
        let mut v = InteriorVolume::from_basis(self.origin, self.across, self.back, self.size, self.floor, self.top, flags)?
            .with_portal(self.doorway[0] as f32, self.doorway[1] as f32, self.open, self.reach as f32)
            .with_portal_fade(FADE_M as f32)
            .with_ambient_floor([1.0; 3], if self.closed { FILL_CLOSED } else { FILL_DAYLIT });
        if glazed {
            let seal = (1.0 - self.glass_roof) as f32;
            v = v.with_roof_sides(seal, seal, self.open);
        }
        if let Some((rgb, density)) = self.haze {
            v = v.with_haze(rgb, density);
        }
        let (lo, hi) = probe.unwrap_or_else(|| bounds(&v));
        let slot = v.probe_box_min[3];
        Some(v.with_probe_box(lo, hi, slot))
    }
}

fn bounds(v: &InteriorVolume) -> ([f32; 3], [f32; 3]) {
    let [a, b] = [v.probe_box_min, v.probe_box_max];
    ([a[0], a[1], a[2]], [b[0], b[1], b[2]])
}

/// The volumes of one room's boxes, which mirror one reflection box so no edge shows between them.
pub fn volumes(parts: &[RoomSpec]) -> Vec<InteriorVolume> {
    let own: Vec<_> = parts.iter().filter_map(|p| p.volume(None)).collect();
    let all = own.iter().map(bounds).reduce(|a, b| {
        (std::array::from_fn(|i| a.0[i].min(b.0[i])), std::array::from_fn(|i| a.1[i].max(b.1[i])))
    });
    let Some((lo, hi)) = all else { return own };
    own.into_iter().map(|v| v.with_probe_box(lo, hi, v.probe_box_min[3])).collect()
}

/// A lamp in a room, the one way: its candela on the daylight's lux scale, its colour at unit
/// luminance so a warm lamp keeps its lumens. One already made so is left as it is.
pub fn lamp(l: GpuShopLight) -> GpuShopLight {
    let bright = l.colour[0] * 0.2126 + l.colour[1] * 0.7152 + l.colour[2] * 0.0722;
    if l.security > 1.5 || bright <= 0.0 {
        return l;
    }
    in_true_lux(GpuShopLight { colour: l.colour.map(|c| c / bright), ..l })
}

/// Every lamp that stands in a room of the base made `lamp`'s way; the others are not touched.
pub fn relight(lamps: &mut [GpuShopLight], rooms: &[InteriorVolume]) {
    let rooms: Vec<_> = rooms.iter().filter(|v| v.flags() & IV_ROOM_BASE != 0).collect();
    for l in lamps {
        // a lamp set into a ceiling stands a little over its room's top
        if rooms.iter().any(|v| v.contains(l.pos) || v.contains([l.pos[0], l.pos[1] - 0.3, l.pos[2]])) {
            *l = lamp(*l);
        }
    }
}

/// How far `eye` is from a volume (m; 0 in it).
fn away(v: &InteriorVolume, eye: [f32; 3]) -> f32 {
    let [x, z] = v.world_to_local([eye[0], eye[2]]);
    let past = |p: f32, lo: f32, hi: f32| (lo - p).max(p - hi).max(0.0);
    let [.., w, d] = v.origin_extent;
    past(x, 0.0, w).hypot(past(z, 0.0, d)).hypot(past(eye[1], v.y_bounds_flags[0], v.y_bounds_flags[1]))
}

/// The table where more rooms stand than it holds: whole rooms (`groups`), the ones `eye` is in
/// and then the nearest, one that is `held` now a little favoured. Only where the eye stands
/// decides, never where it looks, so turning changes no light. The rooms keep their given order.
pub fn nearest(groups: &[Vec<InteriorVolume>], eye: [f32; 3], held: &[InteriorVolume]) -> Vec<InteriorVolume> {
    if groups.iter().map(Vec::len).sum::<usize>() <= MAX_INTERIOR_VOLUMES {
        return groups.concat();
    }
    let score = |g: &Vec<InteriorVolume>| {
        let d = g.iter().map(|v| away(v, eye)).fold(f32::MAX, f32::min);
        if d > 0.0 && g.iter().any(|v| held.contains(v)) { d * HELD_SHARE - HELD_M } else if d > 0.0 { d } else { -2.0 * HELD_M }
    };
    let mut order: Vec<(f32, usize)> = groups.iter().map(score).zip(0..).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut taken = vec![false; groups.len()];
    let mut n = 0;
    for (_, i) in order {
        if n + groups[i].len() <= MAX_INTERIOR_VOLUMES {
            (taken[i], n) = (true, n + groups[i].len());
        }
    }
    groups.iter().zip(taken).filter(|(_, t)| *t).flat_map(|(g, _)| g.iter().copied()).collect()
}

/// Volumes that follow each other with one reflection box are one room.
pub fn rooms_of(volumes: &[InteriorVolume]) -> Vec<Vec<InteriorVolume>> {
    let same = |a: &InteriorVolume, b: &InteriorVolume| a.probe_box_min == b.probe_box_min && a.probe_box_max == b.probe_box_max;
    volumes.chunk_by(same).map(<[_]>::to_vec).collect()
}

/// An open house with no fixed plan, in its front's frame: `s` along `u`, `w` out along `n`.
#[derive(Clone, Debug, Default)]
pub struct Footprint {
    pub origin: [f64; 2],
    pub u: [f64; 2],
    pub n: [f64; 2],
    /// Its walls' outline in the world's plan.
    pub ring: Vec<[f64; 2]>,
    /// The entry recess: its span along the front and the leaf's `w`.
    pub recess: Option<[f64; 3]>,
    /// Each storey's floor and ceiling.
    pub storeys: Vec<[f64; 2]>,
    /// Each window: its middle in the world, and its half width and half height.
    pub panes: Vec<([f64; 3], [f64; 2])>,
}

/// Its rooms' volumes: a box a storey over the outline, three where an entry recess is left
/// outdoors, open on each side that has a window on that storey.
pub fn footprint(f: &Footprint) -> Vec<InteriorVolume> {
    let along = |p: [f64; 2]| {
        let (dx, dz) = (p[0] - f.origin[0], p[1] - f.origin[1]);
        [dx * f.u[0] + dz * f.u[1], dx * f.n[0] + dz * f.n[1]]
    };
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in f.ring.iter().map(|&p| along(p)) {
        lo = std::array::from_fn(|i| lo[i].min(p[i]));
        hi = std::array::from_fn(|i| hi[i].max(p[i]));
    }
    let ([s0, w0], [s1, w1]) = ([lo[0] + WALL_M, lo[1] + WALL_M], [hi[0] - WALL_M, hi[1] - WALL_M]);
    if f.ring.len() < 3 || s1 - s0 < 2.0 || w1 - w0 < 2.0 {
        return vec![];
    }
    // (s from, s to, front w)
    let boxes: Vec<[f64; 3]> = match f.recess.filter(|r| r[2] < w1 - LAP_M && r[2] > w0 + 2.0) {
        None => vec![[s0, s1, w1]],
        Some([r0, r1, leaf]) => {
            let mut out = vec![[s0, s1, leaf]];
            out.extend((r0 - s0 > 0.6).then_some([s0, r0, w1]));
            out.extend((s1 - r1 > 0.6).then_some([r1, s1, w1]));
            out
        }
    };
    let mut parts = vec![];
    for &[floor, top] in &f.storeys {
        let (mut open, mut head, mut front) = (0, 0.0f64, [f64::MAX, f64::MIN]);
        for &([x, y, z], [half_w, half_h]) in &f.panes {
            if !(floor..top).contains(&y) {
                continue;
            }
            let [s, w] = along([x, z]);
            let side = [(w1 - w, IV_PORTAL_FRONT), (w - w0, IV_PORTAL_BACK), (s - s0, IV_PORTAL_LEFT), (s1 - s, IV_PORTAL_RIGHT)]
                .into_iter()
                .min_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
                .map_or(0, |a| a.1);
            open |= side;
            head = head.max(y + half_h - floor);
            if side == IV_PORTAL_FRONT {
                front = [front[0].min(s - half_w), front[1].max(s + half_w)];
            }
        }
        for &[a, b, w] in &boxes {
            let (u0, u1) = ((front[0] - a).max(0.0), (front[1] - a).min(b - a));
            parts.push(RoomSpec {
                origin: [f.origin[0] + f.u[0] * a + f.n[0] * w, f.origin[1] + f.u[1] * a + f.n[1] * w],
                across: f.u,
                back: [-f.n[0], -f.n[1]],
                size: [b - a, w - w0],
                floor,
                top,
                open,
                doorway: if u1 > u0 { [u0, u1] } else { [0.0, 0.0] },
                reach: head,
                ..RoomSpec::default()
            });
        }
    }
    volumes(&parts)
}

/// How an interior of the game takes its light.
pub enum Kind {
    /// On the base; `lamps` is the line of its file that brings its lamps ("" where the rule that
    /// relights the lamps standing in a room takes them).
    Base { lamps: &'static str },
    /// Not a sealed room, and why.
    Open(&'static str),
}

/// Every place that makes an interior: the file (from `native/`), how many volumes or volume
/// specs its code writes out by hand, and what it is. The test below reads the sources, so one
/// written anywhere else, or one more here, fails until it is listed.
pub const INTERIORS: &[(&str, usize, &str, Kind)] = &[
    ("eo-app/src/house.rs", 1, "21 Beaver Street", Kind::Base { lamps: "pub fn lamps(" }),
    ("eo-app/src/house_light.rs", 0, "walk-in house plans: the stucco home, the cafe", Kind::Base { lamps: "room_base::footprint" }),
    ("eo-app/src/house_furnishings.rs", 1, "the furnished stucco house", Kind::Base { lamps: "room_base::lamp" }),
    ("eo-app/src/gas_station.rs", 1, "the gas station shop", Kind::Base { lamps: "" }),
    ("eo-app/src/station.rs", 1, "Embarcadero station, three levels", Kind::Base { lamps: "pub fn shop_lights(" }),
    ("eo-app/src/models.rs", 4, "the Bay Market, and the landmark rooms below", Kind::Base { lamps: "room_base::relight" }),
    ("eo-landmarks/src/ferry_interior.rs", 1, "the Ferry Building's hall", Kind::Base { lamps: "pub fn interior_day_lights(" }),
    ("eo-landmarks/src/ferry_building.rs", 1, "the Ferry Building's arcades", Kind::Open("colonnades open to the street")),
    ("eo-landmarks/src/golden_gate/toll_plaza.rs", 1, "toll plaza canopy", Kind::Open("a roof on posts")),
    ("eo-landmarks/src/bay_bridge.rs", 1, "Bay Bridge lower deck", Kind::Open("a road deck open at its sides")),
    ("eo-landmarks/src/conservatory_interior.rs", 1, "Conservatory of Flowers", Kind::Open("a glasshouse: its glass lets the sky in")),
    ("eo-landmarks/src/dolores_park.rs", 1, "Dolores Park pavilion", Kind::Open("open eaves")),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn room(x: f64) -> RoomSpec {
        RoomSpec {
            origin: [x, 0.0],
            across: [1.0, 0.0],
            back: [0.0, 1.0],
            size: [6.0, 8.0],
            floor: 0.0,
            top: 3.0,
            open: IV_PORTAL_FRONT,
            doorway: [1.0, 3.0],
            reach: 2.2,
            ..RoomSpec::default()
        }
    }

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_base_brings_each_rule_and_each_rule_can_be_refused() {
        let p = |a: &[&str]| part(&args(a), "--room-air", "--no-room-air");
        assert!(!p(&[]) && p(&["--interior-light"]) && p(&["--room-air"]));
        assert!(!p(&["--interior-light", "--no-room-air"]) && !p(&["--no-room-air", "--interior-light"]));
        assert!(!p(&["--interior-light", "--no-interior-light"]));
    }

    /// The stucco home's volume, byte for byte: what `house_light` made before the base.
    #[test]
    fn a_spec_makes_the_stucco_homes_volume() {
        let was = InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [6.0, 8.0], 0.0, 3.0, IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE)
            .unwrap()
            .with_portal(1.0, 3.0, IV_PORTAL_FRONT, 2.2)
            .with_portal_fade(0.05)
            .with_ambient_floor([1.0; 3], 0.04);
        let (off, on) = (room(0.0).marked(None, false).unwrap(), room(0.0).marked(None, true).unwrap());
        assert_eq!(bytemuck::bytes_of(&off), bytemuck::bytes_of(&was));
        assert_eq!(on.flags(), was.flags() | IV_ROOM_BASE);
        assert!(on.meter_share([3.0, 1.5, 4.0]) > 0.99 && on.meter_share([3.0, 1.5, -1.0]) == 0.0);
    }

    #[test]
    fn a_closed_room_seals_the_sun_and_a_glass_roof_lets_its_share_in() {
        let closed = RoomSpec { open: 0, closed: true, ..room(0.0) }.marked(None, true).unwrap();
        assert!(closed.flags() & (IV_SEAL_SUN | IV_SEAL_SKY) == IV_SEAL_SUN | IV_SEAL_SKY);
        assert_eq!(closed.ambient_floor[3], FILL_CLOSED);
        let hall = RoomSpec { glass_roof: 0.25, ..room(0.0) }.marked(None, true).unwrap();
        assert_eq!([hall.portal_rect[0], hall.portal_rect[1]], [0.75, 0.75]);
        assert!(hall.portal_rect[2] as u32 & IV_PORTAL_FRONT != 0);
    }

    #[test]
    fn a_rooms_boxes_share_one_reflection_box() {
        let v = volumes(&[room(0.0), room(6.0)]);
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].probe_box_min, v[0].probe_box_max), (v[1].probe_box_min, v[1].probe_box_max));
        assert_eq!(rooms_of(&v).len(), 1);
    }

    #[test]
    fn a_lamp_in_a_room_shines_in_lux_and_one_outside_is_not_touched() {
        let at = |pos| GpuShopLight { pos, colour: [1.0, 0.425, 0.089], candela: 100.0, security: 1.0, ..bytemuck::Zeroable::zeroed() };
        let room = room(0.0).marked(None, true).unwrap();
        let mut lamps = [at([3.0, 3.1, 4.0]), at([30.0, 2.0, 4.0])];
        let outside = lamps[1];
        relight(&mut lamps, &[room]);
        assert_eq!((lamps[0].security, lamps[0].candela), (2.0, 100.0));
        let c = lamps[0].colour;
        assert!((c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722 - 1.0).abs() < 1e-5);
        assert_eq!(bytemuck::bytes_of(&lamps[1]), bytemuck::bytes_of(&outside));
        assert_eq!(bytemuck::bytes_of(&lamp(lamps[0])), bytemuck::bytes_of(&lamps[0]));
    }

    #[test]
    fn past_the_tables_size_the_near_rooms_stay_and_do_not_swap_on_a_step() {
        let groups: Vec<_> = (0..40).map(|i| vec![room(10.0 * f64::from(i)).marked(None, true).unwrap()]).collect();
        let at = |x: f32| [x, 1.5, 4.0];
        let first = nearest(&groups, at(0.0), &[]);
        assert_eq!(first.len(), MAX_INTERIOR_VOLUMES);
        assert_eq!(first[0], groups[0][0]);
        // half way between keeping the 32nd and taking the 33rd: what is held stays
        let held = nearest(&groups, at(1.0), &first);
        let back = nearest(&groups, at(0.0), &held);
        assert_eq!(held, first);
        assert_eq!(back, held);
        assert!(nearest(&groups, at(395.0), &first).contains(&groups[39][0]));
        assert_eq!(nearest(&groups[..3], at(0.0), &[]).len(), 3);
    }

    #[test]
    fn an_open_house_gets_a_room_a_storey_and_its_entry_stays_outdoors() {
        let f = Footprint {
            origin: [0.0, 0.0],
            u: [1.0, 0.0],
            n: [0.0, 1.0],
            ring: vec![[0.0, 0.0], [8.0, 0.0], [8.0, -12.0], [0.0, -12.0]],
            recess: Some([1.0, 2.5, -3.0]),
            storeys: vec![[0.0, 2.7], [3.0, 5.7]],
            panes: vec![([5.0, 4.0, 0.0], [1.0, 0.7]), ([4.0, 1.5, -12.0], [1.0, 0.7])],
        };
        let v = footprint(&f);
        assert_eq!(v.len(), 6);
        assert_eq!(rooms_of(&v).len(), 1);
        let inside = |p| v.iter().any(|v| v.contains(p));
        assert!(!inside([1.8, 1.0, -1.0]), "the steps");
        assert!(inside([5.0, 1.0, -1.0]) && inside([1.8, 1.0, -5.0]));
        // the upper storey opens to the front, the lower to the back
        assert_eq!(v[0].portal_rect[2] as u32, IV_PORTAL_BACK);
        assert_eq!(v[3].portal_rect[2] as u32, IV_PORTAL_FRONT);
    }

    #[test]
    fn the_shader_is_the_old_text_without_the_switch() {
        let body = crate::wgsl!("draw.wgsl").to_string();
        assert_eq!(draw(body.clone(), false), body);
        let on = draw(body.clone(), true);
        assert!(on.contains("iv_baked_irr = vec3<f32>(0.0); // (`--interior-light`)") && on.contains("if (ivf_room()) { // (`--interior-light`)"));
    }

    #[test]
    fn the_shader_with_the_base_on_is_valid() {
        use crate::look::{AAA_ALL, ShaderFeatures, city_shader_source, with_shader_features};
        for house in [false, true] {
            let f = ShaderFeatures { interior_volumes: true, station: true, escalators: true, station_patina: true, house, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL };
            let src = draw(with_shader_features(f, city_shader_source), true);
            assert!(src.contains("iv_baked_irr = vec3<f32>(0.0); // (`--interior-light`)"), "the station's bake");
            use wgpu::naga;
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }

    /// 21 Beaver Street's room (eo-app house.rs `interior_volume`; its footprint from sf-city, its
    /// floor from the walk-in clip's eye): on the walk up to the open door the doorway rule acts
    /// from 3 m before the leaf, and inside the room is the eye's own.
    #[test]
    fn the_doorway_rule_reaches_beaver_streets_porch() {
        let room = RoomSpec {
            origin: [-1296.1002, 1449.7034],
            across: [0.996639, -0.081916],
            back: [0.103912, 0.994586],
            size: [7.0316, 12.8097],
            floor: 49.62,
            top: 59.6,
            open: IV_PORTAL_FRONT | IV_PORTAL_BACK,
            doorway: [0.0, 7.0316],
            reach: 3.5,
            ..RoomSpec::default()
        }
        .marked(None, true)
        .unwrap();
        // the clip's eyes 3 m and 0.75 m before the leaf, looking where it looks
        for (eye, at, least) in [
            ([-1290.40f32, 51.14, 1445.75], [-1290.02f32, 50.94, 1449.33], 0.7),
            ([-1290.16, 51.28, 1448.06], [-1289.82, 51.08, 1452.12], 0.99),
        ] {
            let to: [f32; 3] = std::array::from_fn(|i| at[i] - eye[i]);
            let len = to.iter().map(|v| v * v).sum::<f32>().sqrt();
            let weight = room.doorway_weight(eye, to.map(|v| v / len));
            assert!(weight > least && room.meter_share(eye) == 0.0, "{eye:?} {weight}");
        }
        let inside = [-1290.80, 51.28, 1451.04];
        assert_eq!((room.meter_share(inside), room.doorway_weight(inside, [0.0, 0.0, 1.0])), (1.0, 0.0));
    }

    /// The code of a file without its tests and comments.
    fn code(path: &Path) -> String {
        let s = std::fs::read_to_string(path).unwrap_or_default();
        let s = s.split("#[cfg(test)]\nmod ").next().unwrap_or_default();
        s.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
    }

    fn written_out(code: &str) -> usize {
        ["InteriorVolume::from_basis(", ".to_interior_volume()", "InteriorVolumeSpec {"]
            .iter()
            .map(|p| {
                code.match_indices(p)
                    .filter(|(at, _)| {
                        let line = code[..*at].rsplit('\n').next().unwrap_or_default();
                        !(line.contains("struct ") || line.contains("impl ") || line.contains("->"))
                    })
                    .count()
            })
            .sum()
    }

    fn sources(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).expect("sources").flatten() {
            let p = e.path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("tests.rs") {
                out.push(p);
            }
        }
    }

    /// A new interior fails here until it is in `INTERIORS`, and a sealed one until it goes
    /// through the base.
    #[test]
    fn every_interior_is_listed_and_goes_through_the_base() {
        let native = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("native");
        let mut files = vec![];
        for krate in ["eo-app/src", "eo-landmarks/src"] {
            sources(&native.join(krate), &mut files);
        }
        for f in &files {
            let name = f.strip_prefix(native).expect("in native").to_string_lossy().replace('\\', "/");
            let n = written_out(&code(f));
            let listed = INTERIORS.iter().find(|i| i.0 == name).map_or(0, |i| i.1);
            assert_eq!(n, listed, "{name}: an interior made outside room_base.rs `INTERIORS` (Docs/INTERIORS.md)");
        }
        for (file, _, what, kind) in INTERIORS {
            let code = code(&native.join(file));
            assert!(!code.is_empty(), "{file} is gone");
            let Kind::Base { lamps } = kind else { continue };
            assert!(code.contains(lamps), "{what}: {file} has no `{lamps}` for its lamps");
            // the landmarks hand their rooms to eo-app, which makes them with the base
            if file.starts_with("eo-app") {
                assert!(code.contains("room_base::RoomSpec") || code.contains("room_base::footprint"), "{what}: {file} makes its volume without the base");
                assert!(code.contains("open:") || code.contains("closed:"), "{what}: {file} declares no openings");
            }
        }
    }
}
