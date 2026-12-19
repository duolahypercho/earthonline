//! Passenger rail. The fixed-step simulation's display time drives the cars,
//! doors and ride camera. Only near sections of the mapped ways are instanced.
use anyhow::{Context, Result};
use eo_agents::{
    GpuAgent,
    feed::Ground,
    library::Library,
    rail::{self, Models},
    rail_geometry as geo,
};
use eo_landmarks::trains::{Alignment, Datum, Route, routes};
use eo_sim::rail::{Service, State};
use glam::{DVec3, Quat, Vec3};
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    path::Path,
    sync::OnceLock,
    time::Instant,
};

mod approaches;
mod journey_info;
mod mission_walk;
pub(crate) mod passenger;
mod riders;
pub(crate) use riders::pose_rider;
mod signs;
mod station_light;
mod terminal;
mod timetable;

fn switch(name: &str) -> bool {
    crate::last_switch_in(&std::env::args().collect::<Vec<_>>(), name).unwrap_or(true)
}

// Read once when creating a journey or a cast. Individual choices override
// the combined look so matched captures can isolate a single change.
pub(crate) fn interior_option_in(args: &[String], name: &str) -> bool {
    crate::last_switch_in(args, name)
        .or_else(|| crate::last_switch_in(args, "rail-cinema"))
        .unwrap_or(false)
}

pub(crate) const JACKET_AVATAR: &str = "male-adult-12";
// Only selected by the opt-in demonstration start. Never replace an
// explicit identity, a generated wardrobe or a custom player.
pub(crate) fn select_jacket(lib: &mut Library) {
    let model = lib.meta.people_models.iter().copied().find(|&model| {
        lib.meta.model_names.get(model as usize).is_some_and(|id| id == JACKET_AVATAR)
    });
    if let Some(model) = model {
        lib.meta.player_model = model;
        match eo_agents::rocketbox::install_player_wardrobe(lib) {
            Ok(true) => eprintln!("rail: native 2048 px jacket colour and normals installed"),
            Ok(false) => eprintln!("rail: retaining the installed character atlas"),
            Err(e) => eprintln!("rail: high-detail jacket unavailable ({e:#}), retaining the verified original atlas"),
        }
    } else {
        eprintln!("rail: requested jacket unavailable, preserving the selected player");
    }
}

pub(super) fn cinema_look(args: &[String], look: &mut eo_render::look::LookOptions) {
    if crate::last_switch_in(args, "rail-cinema") != Some(true) {
        return;
    }
    let on = |flag| crate::last_switch_in(args, flag).unwrap_or(true);
    look.rail_cinema = true;
    look.rail_lighting = on("rail-lighting");
    look.rail_finish = on("rail-finish");
    look.rail_rt = look.rail_lighting
        && look.rail_finish
        && on("rail-cabin")
        && on("rail-glazing")
        && crate::last_switch_in(args, "rail-rt").unwrap_or(true);
    look.brushed_metal = on("brushed-metal");
    look.cinematic_reflections = on("cinematic-reflections");
    look.sky.screen_reflect = on("screen-reflect") && on("wet-surfaces");
    look.anamorphic = on("anamorphic");
    if look.anamorphic && look.sky.cine_camera && on("anamorphic-lens") {
        look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ANAMORPHIC;
    } else {
        look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ANAMORPHIC;
    }
}

pub(crate) fn interior_option(name: &str) -> bool {
    #[cfg(test)]
    if std::env::var_os("EO_RAIL_CINEMA").is_some() {
        return true;
    }
    static ARGS: OnceLock<Vec<String>> = OnceLock::new();
    interior_option_in(ARGS.get_or_init(|| std::env::args().collect()), name)
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    eo_landmarks::features::subway() && *ON.get_or_init(|| switch("trains"))
}

pub(crate) fn riders_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && *ON.get_or_init(|| switch("rail-riders"))
}

const TILE: f64 = 96.;
type Cell = (i32, i32);
fn cell(x: f64, z: f64) -> Cell {
    ((x / TILE).floor() as i32, (z / TILE).floor() as i32)
}

struct Line {
    r: &'static Route,
    path: Alignment,
    service: Service,
    models: Models,
    signs: Vec<u32>,
    destination: u32,
    readouts: signs::Readouts,
    cabin_light: bool,
    passenger_info: bool,
    glazing: bool,
    mission_service: Option<usize>,
    platform_fits: Vec<PlatformFit>,
    exchanges: Vec<Vec<riders::Exchange>>,
    cars: Vec<f64>,
    ground: Ground,
}

/// The two sides of an island share the space between mapped track centres.
/// Keep gauge, boarding clearance and the full tactile strip unchanged.
#[derive(Clone, Copy, Default)]
struct PlatformFit {
    hinge: f32,
    scale: f32,
}

impl PlatformFit {
    fn island(l: &Line, other: &Line, index: usize) -> Self {
        let stop = &l.r.stops[index];
        if stop.side != "left" || stop.name == "Embarcadero" {
            return Self::default();
        }
        let Some(j) = other
            .r
            .stops
            .iter()
            .position(|s| s.name == stop.name && s.side == "left")
        else {
            return Self::default();
        };
        let span = l.span(index).min(other.span(j));
        let n = (span / (geo::LENGTH as f64 * 0.5)).ceil().max(1.) as i32;
        let mut gap = f32::INFINITY;
        for k in -n..=n {
            let ds = span * k as f64 / n as f64;
            let [x, z] = l.path.xz_at(l.service.calls[index].distance + ds);
            let [u, v] = other.path.xz_at(other.service.calls[j].distance - ds);
            gap = gap.min((x - u).hypot(z - v) as f32);
        }
        let [edge, _, width] = geo::platform(l.tier() == 0, l.tier() == 2);
        let hinge = edge + geo::WARNING;
        let wall = if l.path.underground(l.service.calls[index].distance) {
            0.16
        } else {
            0.
        };
        let scale = ((gap * 0.5 - wall - hinge) / (width - geo::WARNING)).clamp(0.05, 1.);
        Self { hinge, scale }
    }

    fn position(self, x: f32) -> f32 {
        if self.hinge == 0. {
            x
        } else {
            x.min(self.hinge) + (x - self.hinge).max(0.) * self.scale
        }
    }

    // The low byte holds the model kind and bit eight toggles weathering.
    // Higher bits carry the pivot in mm and an 11-bit fixed-point scale.
    fn bits(self) -> u32 {
        if self.hinge == 0. || self.scale == 1. {
            return 0;
        }
        (((self.hinge * 1000.).round() as u32) << 9) | (((self.scale * 2047.).round() as u32) << 21)
    }
}

fn facing(v: Vec3) -> Quat {
    let dir = v.normalize_or(Vec3::Z);
    Quat::from_rotation_y(dir.x.atan2(dir.z)) * Quat::from_rotation_x(-dir.y.asin())
}

impl Line {
    fn point(&self, at: f64) -> DVec3 {
        let mut point = DVec3::from(self.path.point(at, &|x, z| self.ground.y(x, z)));
        // Dedicated rail beds rest on grade. Tram rails remain flush with
        // paving. Ease back to the tunnel datum over one car at a portal.
        let lift = match self.tier() {
            0 => geo::OPEN_RAIL_HEIGHT,
            2 => geo::CALTRAIN_RAIL_HEIGHT,
            _ => match &self.ground {
                Ground::Street(w) => {
                    let o = &w.o;
                    (o.junction_paint_lift + (o.junction_paint_lift - o.marking_lift).abs()) as f32
                }
                _ => 0.,
            },
        };
        if lift > 0. {
            let factor = self
                .path
                .tunnels
                .iter()
                .find(|&&[a, b]| at >= a && at <= b)
                .map_or(1., |&[a, b]| {
                    (1. - (at - a).min(b - at) / self.cars[0]).max(0.)
                });
            point.y += factor * f64::from(lift);
        }
        point
    }

    fn sample_or_terminus(&self, time: f64, trip: i64) -> State {
        self.service.trip(time, trip).unwrap_or_else(|| {
            // Keep an occupied set at its final boarding point. An observer
            // must never be silently reassigned to another departure.
            let (start, end) = self
                .service
                .trip_bounds(trip)
                .expect("selected trip must exist");
            let last = self
                .service
                .trip(time.clamp(start, end), trip)
                .expect("in-service sample");
            State {
                speed: 0.,
                doors: 1.,
                ..last
            }
        })
    }

    fn station(&self, at: f64) -> (usize, f64) {
        let stops = &self.service.calls;
        let next = stops
            .partition_point(|c| c.distance < at)
            .min(stops.len() - 1);
        let prev = next.saturating_sub(1);
        let i = if at - stops[prev].distance < stops[next].distance - at {
            prev
        } else {
            next
        };
        (i, at - stops[i].distance)
    }

    fn tier(&self) -> usize {
        match self.r.line.as_str() {
            "BART" => 0,
            "Caltrain" => 2,
            _ => 1,
        }
    }

    fn span(&self, i: usize) -> f64 {
        let stop = &self.r.stops[i];
        let length = stop.length.unwrap_or(0.);
        if stop.name == "Embarcadero" {
            return if self.tier() == 0 { 158. } else { 125. } * eo_data::groundscale::scale();
        }
        0.5 * length * eo_data::groundscale::scale()
    }

    /// Keep transition light on an entire car while it crosses a portal.
    fn lighting(&self, at: f64) -> f32 {
        let (i, d) = self.station(at);
        if !self.path.underground(at) {
            return 0.;
        }
        let edge = self.span(i) - d.abs();
        1. + ((edge + 8.) / 16.).clamp(0., 1.) as f32
    }

    fn boarding(&self, i: usize) -> f32 {
        if self.r.stops[i].side == "left" {
            1.
        } else {
            -1.
        }
    }

    // Eight BART stops with 32 positions per interval. Exact multiples
    // mark dwell, so "Next stop" never appears before a train has departed.
    // Bit 20 is reserved for the moving glass. Island fits start at bit 21.
    fn display_position(&self, state: State) -> u32 {
        if !self.passenger_info || self.r.line != "BART" {
            return 0;
        }
        let here = self.service.calls[state.stop].distance;
        let progress = if state.speed > 0.
            && state.distance > here
            && let Some(next) = self.service.calls.get(state.stop + 1)
        {
            let fraction = (state.distance - here) / (next.distance - here);
            (fraction * 32.).round().clamp(1., 31.) as u32
        } else {
            0
        };
        ((state.stop as u32 * 32) + progress) << 12
    }

    // Cars don't use the island width in bits 21..31. Use that space for
    // chainage within a nominal tunnel bay (3.9 mm resolution), never the
    // dot product of world position and heading, which jumps on a bend.
    fn lamp_phase(chainage: f64) -> u32 {
        let bay = f64::from(geo::LENGTH);
        ((chainage.rem_euclid(bay) * (2048. / bay)) as u32 & 2047) << 21
    }

    fn car(&self, state: State, i: usize) -> GpuAgent {
        // Midpoint of the truck centres. Each car takes its own chord of
        // the curve, so a long consist wraps around a bend.
        let length = self.cars[i];
        let s = state.distance + self.cars.iter().sum::<f64>() * 0.5
            - self.cars[..i].iter().sum::<f64>()
            - length * 0.5;
        let a = self.point(s - length * 0.32);
        let b = self.point(s + length * 0.32);
        let tail = i > 0 && i == self.cars.len() - 1;
        let flip = if tail { -1. } else { 1. };
        GpuAgent {
            pos: ((a + b) * 0.5).as_vec3().to_array(),
            rot: facing((b - a).as_vec3() * flip).to_array(),
            model: if i == 0 || tail {
                self.models.cab
            } else {
                self.models.coach
            },
            color: self.destination,
            scale: 1.,
            // Bits 10..11 select the car's ceiling and lamp arrangement.
            clip: rail::CAR
                | self.display_position(state)
                | (u32::from(self.glazing) << 20)
                | if self.cabin_light {
                    rail::CABIN_LIGHT | ((self.tier() as u32) << 10) | Self::lamp_phase(s)
                } else {
                    0
                },
            anim: self.lighting(s),
            steer: flip,
            clip_phase: state.doors as f32 * self.boarding(state.stop) * flip,
            speed: state.speed as f32,
            ..Default::default()
        }
    }

    /// Pack the two nearest BART door centres in the module's paint slot.
    /// The high byte stays opaque, bits 22..23 distinguish the Caltrain taper.
    /// Each centre is an offset along local +Z in 8 mm steps. 2047 is empty.
    /// Recompute only when streaming the tile, never as a train passes.
    fn boarding_marks(&self, stop: usize, d: f64, pos: Vec3, axis: Vec3) -> u32 {
        let dwell = State {
            distance: self.service.calls[stop].distance,
            stop,
            speed: 0.,
            doors: 1.,
        };
        let mut start = self.cars.iter().sum::<f64>() * 0.5 - d;
        let mut marks = [0x7ff; 2];
        let mut slots = marks.iter_mut();
        for (i, &length) in self.cars.iter().enumerate() {
            let center = start - 0.5 * length;
            start -= length;
            // The longest section is 12 m. Include marks straddling its ends.
            // Three doors span at least 14.134 m, so two slots suffice.
            if center.abs() > 7. + length * 0.5 {
                continue;
            }
            let tail = i + 1 == self.cars.len();
            let cabin = eo_player::rail::Layout::for_car(0, i == 0 || tail);
            // Truck chords and platform tangents diverge on curves at Glen
            // Park. Project the actual threshold onto the strip at dwell.
            let car = self.car(dwell, i);
            let rot = Quat::from_array(car.rot);
            let x = car.clip_phase * cabin.half_width() as f32;
            for &door in cabin.doors() {
                let threshold =
                    Vec3::from(car.pos) + rot * Vec3::new(x, cabin.floor() as f32, door as f32);
                let offset = (threshold - pos).dot(axis);
                if offset.abs() <= 6.8
                    && let Some(mark) = slots.next()
                {
                    *mark = (1024. + offset * 125.).round() as u32;
                }
            }
        }
        0xff40_0000 | marks[0] | (marks[1] << 11)
    }

    fn section(
        &self,
        start: f64,
        end: f64,
        miters: [f32; 2],
        embedded: bool,
        out: &mut Vec<GpuAgent>,
        riders: Option<&mut riders::Roster>,
    ) -> bool {
        let at = (start + end) * 0.5;
        let (i, d) = self.station(at);
        let stop = &self.r.stops[i];
        let span = self.span(i);
        let inside = d.abs() < span;
        if inside && stop.name == "Embarcadero" {
            return false;
        }
        let tunnel = self.path.underground(at);
        let hall = tunnel && inside && self.tier() != 2;
        let high = inside && !tunnel && (self.tier() != 1 || self.r.line == "T" || span >= 40.);
        let side = self.boarding(i);
        let a = self.point(start);
        let b = self.point(end);
        let len = (b - a).length() as f32;
        if len < 0.001 {
            return false;
        }
        let dir = (b - a).as_vec3() / len;
        let rot = facing(dir * side);
        let pos = ((a + b) * 0.5).as_vec3();
        let light = if hall {
            2.
        } else if tunnel {
            1.
        } else {
            0.
        };
        let model = if hall {
            self.models.station_hall(&stop.name, self.r.line.as_str())
        } else if tunnel {
            self.models.bore
        } else if high {
            self.models.surface
        } else {
            self.models.track
        };
        let fit = if high || hall {
            self.platform_fits[i]
        } else {
            PlatformFit::default()
        };
        let module = GpuAgent {
            pos: pos.to_array(),
            model,
            rot: rot.to_array(),
            // A dark module tint tells the vertex pass to omit only the
            // pavement strips already drawn by the Ferry Building corridor.
            color: if (hall || high) && self.tier() == 0 {
                self.boarding_marks(i, d, pos, rot * Vec3::Z)
            } else if embedded && !tunnel {
                0xff00_0000
            } else {
                u32::MAX
            },
            scale: 1.,
            anim: light,
            clip: rail::MODULE | fit.bits(),
            steer: len / geo::LENGTH,
            // For a reversed section local X and Z both change sign.
            // Read the two end slopes in reverse order as well.
            speed: miters[usize::from(side < 0.)],
            clip_phase: miters[usize::from(side > 0.)],
            ..Default::default()
        };
        out.push(module);
        let center = self.service.calls[i].distance;
        let contains = |s: f64| s >= start && s < end;
        if hall {
            for edge in [center - span, center + span] {
                if (start - edge).abs() < 0.001 || (end - edge).abs() < 0.001 {
                    out.push(GpuAgent {
                        pos: self.point(edge).as_vec3().to_array(),
                        model: self.models.station_end(&stop.name),
                        steer: 1.,
                        clip: rail::SIGN | fit.bits(),
                        ..module
                    });
                }
            }
        }
        let repeats = if hall || high {
            (span / 24.).floor() as i32
        } else {
            0
        };
        let j = (d / 24.).round() as i32;
        let mark = center + 24. * j as f64;
        let placed_platform = if let Some(roster) = riders.filter(|_| hall || high) {
            let post_z = (high && j.abs() <= repeats).then_some((mark - at) as f32 * side);
            roster.platform(module, fit, self.tier(), post_z);
            true
        } else {
            false
        };
        if j.abs() <= repeats && contains(mark) {
            let mut foot = self.point(mark).as_vec3();
            let model = if hall {
                self.models.station_board(&stop.name, j)
            } else {
                let [edge, h, width] = geo::platform(self.tier() == 0, self.tier() == 2);
                let offset = if high {
                    fit.position(edge + width - 1.65)
                } else {
                    edge + 0.9
                };
                foot += rot * Vec3::new(offset, if high { h } else { 0. }, 0.);
                if !high {
                    foot.y = self.ground.y(foot.x as f64, foot.z as f64) as f32;
                }
                self.models.stop
            };
            let mut board = GpuAgent {
                model,
                pos: foot.to_array(),
                clip: rail::SIGN | fit.bits(),
                color: self.signs[i],
                steer: 1.,
                ..module
            };
            if let Some(route) = self.mission_service
                && rail::mission_index(&stop.name).is_some()
            {
                // Fixed sign instances do not use the track's two miter
                // slopes. Resolve their service at draw time, after culling.
                board.clip_phase = (2 + route) as f32;
                board.speed = i as f32;
            }
            out.push(board);
        }
        placed_platform
    }

    /// Whether this way also supplied platform places for the riders.
    fn modules(
        &self,
        index: usize,
        out: &mut Vec<GpuAgent>,
        mut riders: Option<&mut riders::Roster>,
    ) -> bool {
        let a = self.path.d[index];
        let b = self.path.d[index + 1];
        // Join the two end planes on the tangent bisector. Without this
        // miter the outside of a bend opens a wedge of daylight in the tube.
        let axis = |i: usize| {
            let p = self.path.xz[i];
            let q = self.path.xz[i + 1];
            glam::DVec2::new(q[0] - p[0], q[1] - p[1]).normalize()
        };
        let dir = axis(index);
        let miter = |other: glam::DVec2| {
            (dir.perp_dot(other) / (1. + dir.dot(other)).max(0.001)).clamp(-0.5, 0.5) as f32
        };
        let incoming = if index > 0 {
            miter(axis(index - 1))
        } else {
            0.
        };
        let outgoing = if index + 2 < self.path.d.len() {
            miter(axis(index + 1))
        } else {
            0.
        };
        // Match load_corridor_runs: a way segment belongs to the
        // existing streetcar coverage if either surveyed end is inside.
        let muni = self.tier() == 1;
        let embedded = muni && eo_landmarks::features::tram_tracks() && {
            let [cx, cz] = eo_landmarks::ferry_building::spec().tower.centre_surveyed;
            self.r.points[index..=index + 1]
                .iter()
                .any(|p| (p[0] - cx).hypot(p[1] - cz) <= eo_landmarks::tram::CORRIDOR_M)
        };
        // End modules meet the exact platform limits, even on long straight
        // ways. Partition at a stop rather than putting a seam through its sign.
        let mut left = a;
        let mut placed_platform = false;
        let mut interval = |end: f64| {
            if end <= left {
                return;
            }
            let at = (left + end) * 0.5;
            let (i, delta) = self.station(at);
            let platform =
                delta.abs() < self.span(i) && (self.r.line == "T" || self.span(i) >= 40.);
            let count = if muni && !self.path.underground(at) && !platform && !embedded {
                ((end - left) / eo_landmarks::tram::PIECE_M).ceil()
            } else {
                ((end - left) / f64::from(geo::LENGTH)).round()
            }
            .max(1.) as usize;
            let step = (end - left) / count as f64;
            for j in 0..count {
                let slopes = [
                    if left == a && j == 0 { incoming } else { 0. },
                    if end == b && j + 1 == count {
                        outgoing
                    } else {
                        0.
                    },
                ];
                placed_platform |= self.section(
                    left + j as f64 * step,
                    left + (j + 1) as f64 * step,
                    slopes,
                    embedded,
                    out,
                    riders.as_deref_mut(),
                );
            }
            left = end;
        };
        for (i, c) in self.service.calls.iter().enumerate() {
            for edge in [c.distance - self.span(i), c.distance + self.span(i)] {
                if edge > a && edge < b {
                    interval(edge);
                }
            }
        }
        interval(b);
        placed_platform
    }
}

#[derive(Clone, Copy)]
enum Horizon {
    Arch(u32),
    Hall([u32; 2]),
}

impl Horizon {
    fn profiles(fleets: [Models; 3]) -> HashMap<u32, Self> {
        let mut profiles = HashMap::new();
        for fleet in fleets {
            profiles.insert(fleet.bore, Self::Arch(fleet.horizon));
            if let Some(ends) = fleet.hall_horizon {
                // Only standard closed halls. Open island stairs at Mission
                // and Central Subway use different, deliberately absent IDs.
                for hall in [fleet.hall, fleet.central, fleet.vault, fleet.glen] {
                    profiles.insert(hall, Self::Hall(ends));
                }
            }
        }
        profiles
    }
}

/// Two connected underground modules. Resolve adjacency once per tile, since
/// shared routes and the tile index can put neighbours far apart in the list.
struct BoreJoint {
    ends: [usize; 2],
    profile: Horizon,
}

impl BoreJoint {
    fn collect(nearby: &[GpuAgent], models: &HashMap<u32, Horizon>, joints: &mut Vec<Self>) {
        // A third end at a Muni junction invalidates the entire cut,
        // regardless of which of its branches the tile supplied first.
        enum Contact {
            Single(Vec3),
            Pair(BoreJoint),
            Junction,
        }
        let mut contacts = Vec::new();
        let mut ends = HashMap::new();
        for (index, a) in nearby.iter().enumerate() {
            let Some(&profile) = models.get(&a.model) else {
                continue;
            };
            let forward = Quat::from_array(a.rot) * Vec3::Z;
            for axis in [forward, -forward] {
                let p = Vec3::from(a.pos) + axis * (0.5 * geo::LENGTH * a.steer);
                // Rounded module transforms can straddle a cell boundary.
                // Include elevation so stacked tunnels keep independent cuts.
                // Near Forest Hill the surveyed end of a platform splits
                // off a 2.6 mm section. Scale the tolerance with coordinate
                // precision so its two cuts remain distinct.
                let eps = (p.abs().max_element() * (2. * f32::EPSILON)).clamp(0.00025, 0.005);
                let cell = |v: Vec3| (v * 500.).floor().as_ivec3();
                let lo = cell(p - Vec3::splat(eps));
                let hi = cell(p + Vec3::splat(eps));
                let other = (lo.x..=hi.x)
                    .flat_map(|x| (lo.y..=hi.y).map(move |y| (x, y)))
                    .flat_map(|(x, y)| {
                        (lo.z..=hi.z).map(move |z| (a.model, a.clip, glam::IVec3::new(x, y, z)))
                    })
                    .find_map(|key| {
                        let &(j, point, slot) = ends.get(&key)?;
                        (j != index && p.distance_squared(point) < eps * eps).then_some((j, slot))
                    });
                if let Some((j, slot)) = other {
                    contacts[slot] = match &contacts[slot] {
                        Contact::Single(dir) if axis.dot(*dir) < -0.5 => Contact::Pair(Self {
                            ends: [j, index],
                            profile,
                        }),
                        _ => Contact::Junction,
                    };
                } else {
                    ends.insert((a.model, a.clip, cell(p)), (index, p, contacts.len()));
                    contacts.push(Contact::Single(axis));
                }
            }
        }
        joints.clear();
        joints.extend(contacts.into_iter().filter_map(|c| match c {
            Contact::Pair(joint) => Some(joint),
            _ => None,
        }));
    }

    fn clipped(&self, nearby: &[GpuAgent], near: impl Fn([f32; 3]) -> bool) -> Option<GpuAgent> {
        let [a, b] = self.ends.map(|i| &nearby[i]);
        let (kept, omitted) = match (near(a.pos), near(b.pos)) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            _ => return None,
        };
        let mut cap = *kept;
        cap.anim = 1.;
        cap.color = u32::MAX;
        let rot = Quat::from_array(kept.rot);
        let toward = Vec3::from(omitted.pos) - Vec3::from(kept.pos);
        let positive = (rot * Vec3::Z).dot(toward) > 0.;
        cap.model = match self.profile {
            Horizon::Hall(ends) => ends[usize::from(positive)],
            Horizon::Arch(model) => {
                if !positive {
                    // Rotate both X and Z. The negative end's miter keeps its sign.
                    cap.rot = (rot * Quat::from_xyzw(0., 1., 0., 0.)).to_array();
                    cap.clip_phase = kept.speed;
                }
                model
            }
        };
        Some(cap)
    }
}

pub struct Network {
    lines: Vec<Line>,
    // Direction masks include every line that shares a way. Tile geometry
    // below deliberately keeps a single copy of that same piece of rail.
    route_cells: HashMap<Cell, u64>,
    retained: Option<passenger::Ticket>,
    // Only compact references to source ways live in the index. Retain a
    // bounded neighbourhood of transforms while the camera stays in a tile.
    tiles: HashMap<Cell, Vec<(usize, usize)>>,
    current: Option<Cell>,
    nearby: Vec<GpuAgent>,
    horizon_models: Option<HashMap<u32, Horizon>>,
    bore_joints: Vec<BoreJoint>,
    // Per way in the current neighbourhood, its range in `nearby`.
    // None for ways whose rider places must be rebuilt before reservation.
    sections: HashMap<(usize, usize), Option<std::ops::Range<usize>>>,
    entrances: Vec<GpuAgent>,
    terminal: Vec<eo_landmarks::trains::TerminalIsland>,
    has_tracks: bool,
    patina: bool,
    riders: Option<riders::Roster>,
}

impl Network {
    pub fn load(
        lib: &mut Library,
        root: &Path,
        cache: Option<&Path>,
        ground: Ground,
        files: &std::collections::BTreeMap<String, std::path::PathBuf>,
    ) -> Result<(Option<Self>, Option<String>)> {
        let (datum, wells) =
            crate::subway_life::rail_station().context("missing Embarcadero rail datum")?;
        let data = routes()?;
        let models = match rail::install_replacing(lib, root, cache, !switch("trains-cache"), files) {
            Ok(models) => models,
            Err(error) if files.is_empty() => return Ok((None, Some(format!("train service unavailable: {error:#}")))),
            Err(error) => return Err(error),
        };
        let mut network = Self::from_routes(
            lib,
            ground,
            models,
            data,
            &datum,
            cache,
            switch("central-subway"),
        )?;
        if switch("rail-terminal") {
            network.terminal = eo_landmarks::trains::terminal_islands()?;
        }
        if switch("rail-entrances") {
            network.place_entrances(&wells)?;
        }
        Ok((Some(network), None))
    }

    // Use the same mouths, bearings and top landings as the playable
    // escalators. No second street/elevation sample at a sloping sidewalk.
    fn place_entrances(&mut self, wells: &[eo_landmarks::subway_well::Well]) -> Result<()> {
        let (model, color) = self
            .lines
            .iter()
            .find_map(|l| {
                let i = l.r.stops.iter().position(|s| s.name == "Embarcadero")?;
                Some((l.models.entrance, l.signs[i]))
            })
            .context("missing Embarcadero entrance sign")?;
        self.entrances = wells
            .iter()
            .map(|w| GpuAgent {
                pos: [w.p[0] as f32, w.top_y as f32, w.p[1] as f32],
                rot: facing(Vec3::new(w.u[0] as f32, 0., w.u[1] as f32)).to_array(),
                model,
                color,
                scale: 1.,
                steer: w.open as f32 / rail::ENTRANCE_LENGTH,
                clip: rail::ENTRANCE,
                ..Default::default()
            })
            .collect();
        self.current = None;
        Ok(())
    }

    fn from_routes(
        lib: &mut Library,
        ground: Ground,
        models: [Models; 3],
        data: &'static [Route],
        datum: &Datum,
        cache: Option<&Path>,
        central: bool,
    ) -> Result<Self> {
        let t = Instant::now();
        let mut lines = vec![];
        let mut route_cells = HashMap::<Cell, u64>::new();
        anyhow::ensure!(
            data.len() <= 64,
            "too many rail directions for the spatial index"
        );
        let mut tiles = HashMap::<Cell, Vec<(usize, usize)>>::new();
        let mut seen = HashSet::new();
        let mut labels = HashMap::new();
        let mut print = signs::Print::new(cache, !switch("trains-cache"));
        let destinations = switch("rail-destinations");
        let cabin_light = switch("rail-cabin");
        let mission = switch("mission-stations");
        let passenger_info = switch("rail-information");
        let glazing = switch("rail-glazing");
        let text = passenger_info.then(|| print.passenger_labels(&mut lib.materials));
        let elevation = |x, z| match &ground {
            Ground::Street(w) => w.ground(x, z),
            _ => ground.y(x, z),
        };
        for r in data {
            let tier = match r.line.as_str() {
                "BART" => 0,
                "Caltrain" => 2,
                _ => 1,
            };
            // Never cook a distant street tile just to set a portal or
            // anchor a tunnel grade. The live surface is sampled locally
            // by Line::point only as a section enters the neighbourhood.
            let paired = ((central && r.line == "T") || (mission && r.line == "BART"))
                .then(|| {
                    data.iter()
                        .find(|o| o.line == r.line && o.direction != r.direction)
                })
                .flatten();
            let path = Alignment::new(r, datum, &|x, z| {
                // Opposite halves of an open island share one elevation.
                // Do not sample the two sides of a sloping street separately.
                let k = eo_data::groundscale::scale();
                if let Some(other) = paired
                    && let Some(stop) = r.stops.iter().find(|s| {
                        let [u, v] = r.points[s.index];
                        [u * k, v * k] == [x, z]
                            && (r.line == "T" || rail::mission_index(&s.name).is_some())
                            && r.tunnels.iter().any(|&[a, b]| (a..=b).contains(&s.index))
                    })
                    && let Some(mate) = other.stops.iter().find(|s| s.name == stop.name)
                {
                    let [u, v] = other.points[mate.index];
                    return elevation((x + u * k) * 0.5, (z + v * k) * 0.5);
                }
                elevation(x, z)
            });
            let destination = 0xff00_0000 | (lib.materials.len() as u32);
            print.append(
                &mut lib.materials,
                signs::headsign(&r.line, r.direction, destinations),
            );
            let mut signs = vec![];
            for s in &r.stops {
                let color = *labels.entry(&s.name).or_insert_with(|| {
                    let base = lib.materials.len() as u32;
                    print.append(&mut lib.materials, &s.name);
                    0xff000000 | base
                });
                signs.push(color);
            }
            if let Some(words) = &text {
                signs::attach_display(
                    &mut lib.materials,
                    words,
                    destination,
                    models[tier].system_map,
                    r,
                    &signs,
                )?;
            }
            anyhow::ensure!(
                lib.materials.len() <= 65536,
                "rail labels exceed material index range"
            );
            let mut distances: Vec<_> = r.stops.iter().map(|s| path.d[s.index]).collect();
            let reference = r
                .stops
                .iter()
                .position(|s| s.name == "Embarcadero")
                .unwrap_or(0);
            let cars = match tier {
                0 => vec![21.336; 6],
                2 => vec![27.495, 25.11, 25.11, 25.11, 25.11, 25.11, 27.495],
                _ => vec![
                    22.87;
                    if matches!(r.line.as_str(), "J" | "K") {
                        1
                    } else {
                        2
                    }
                ],
            };
            // A terminal platform centre can be less than half a train
            // from the buffer. Keep both cabs on the surveyed way.
            let half_train = cars.iter().sum::<f64>() * 0.5;
            let last = distances.len() - 1;
            distances[0] = distances[0].max(half_train);
            distances[last] = distances[last].min(path.d.last().unwrap() - half_train);
            let service = Service::new(&r.line, r.direction == 1, &distances, reference);
            for (i, w) in r.points.windows(2).enumerate() {
                // A shared way on the Market St trunk is drawn once.
                let key = |p: [f64; 2]| p.map(|v| (v * 100.).round() as i32);
                let shared = !seen.insert((tier, key(w[0]), key(w[1])));
                let [x, z] = path.xz[i];
                let [u, v] = path.xz[i + 1];
                let lo = cell(x.min(u), z.min(v));
                let hi = cell(x.max(u), z.max(v));
                // 186 m render radius + longest half consist, rounded up in cells.
                for a in lo.0 - 3..=hi.0 + 3 {
                    for b in lo.1 - 3..=hi.1 + 3 {
                        *route_cells.entry((a, b)).or_default() |= 1 << lines.len();
                    }
                }
                if shared {
                    continue;
                }
                for a in lo.0..=hi.0 {
                    for b in lo.1..=hi.1 {
                        tiles.entry((a, b)).or_default().push((lines.len(), i));
                    }
                }
            }
            lines.push(Line {
                r,
                path,
                service,
                models: if paired.is_some() && r.line == "BART" {
                    models[tier].with_mission(r.direction)
                } else if paired.is_some() {
                    models[tier].with_central_subway()
                } else {
                    models[tier]
                },
                signs,
                destination,
                readouts: signs::Readouts::default(),
                cabin_light,
                passenger_info,
                glazing,
                mission_service: (r.line == "BART" && mission && passenger_info)
                    .then_some(lines.len()),
                platform_fits: vec![],
                exchanges: vec![],
                cars,
                ground: ground.clone(),
            });
        }
        for i in 0..lines.len() {
            let l = &lines[i];
            let other = lines
                .iter()
                .find(|o| o.r.line == l.r.line && o.r.direction != l.r.direction)
                .context("missing return service")?;
            lines[i].platform_fits = (0..l.r.stops.len())
                .map(|j| PlatformFit::island(l, other, j))
                .collect();
        }
        timetable::install(&mut lines);
        signs::scheduled_labels(&mut lines, &mut lib.materials, &mut print, destinations)?;
        let mut riders = riders::Roster::new(lib);
        if let Some(roster) = &mut riders {
            roster.assign(&mut lines);
        }
        eprintln!(
            "startup: rail service {:.1} ms, {} directed lines, {} stop calls",
            t.elapsed().as_secs_f64() * 1e3,
            lines.len(),
            lines.iter().map(|l| l.r.stops.len()).sum::<usize>()
        );
        Ok(Self {
            lines,
            route_cells,
            retained: None,
            tiles,
            current: None,
            nearby: vec![],
            horizon_models: interior_option("rail-lighting").then(|| Horizon::profiles(models)),
            bore_joints: Vec::new(),
            sections: HashMap::new(),
            entrances: vec![],
            terminal: vec![],
            has_tracks: false,
            patina: switch("train-patina"),
            riders,
        })
    }

    fn refresh(&mut self, c: Cell) {
        if self.current == Some(c) {
            return;
        }
        self.current = Some(c);
        let mut nearby = Vec::with_capacity(self.nearby.len());
        if let Some(roster) = &mut self.riders {
            roster.clear_platforms();
        }
        let mut drawn = HashMap::with_capacity(self.sections.len());
        for x in c.0 - 2..=c.0 + 2 {
            for z in c.1 - 2..=c.1 + 2 {
                if let Some(list) = self.tiles.get(&(x, z)) {
                    for &(line, i) in list {
                        let key = (line, i);
                        let Entry::Vacant(entry) = drawn.entry(key) else {
                            continue;
                        };
                        // Keep first-visit order even when a way spans several cells.
                        // Station times and wear are applied to copies in append().
                        let start = nearby.len();
                        if let Some(Some(range)) = self.sections.get(&key) {
                            nearby.extend_from_slice(&self.nearby[range.clone()]);
                        } else if self.lines[line].modules(i, &mut nearby, self.riders.as_mut()) {
                            entry.insert(None);
                            continue;
                        }
                        entry.insert(Some(start..nearby.len()));
                    }
                }
            }
        }
        if let Some(models) = &self.horizon_models {
            BoreJoint::collect(&nearby, models, &mut self.bore_joints);
        }
        self.nearby = nearby;
        self.nearby
            .extend(self.entrances.iter().copied().filter(|entry| {
                let (x, z) = cell(entry.pos[0] as f64, entry.pos[2] as f64);
                (x - c.0).abs() <= 2 && (z - c.1).abs() <= 2
            }));
        if !self.terminal.is_empty()
            && let Some(line) = self.lines.iter().find(|l| l.r.line == "Caltrain")
        {
            terminal::append(
                c,
                &self.terminal,
                &line.ground,
                line.models.surface,
                &mut self.nearby,
            );
            approaches::append(c, &self.terminal, &self.lines, line, &mut self.nearby);
        }
        self.has_tracks = !drawn.is_empty() || !self.nearby.is_empty();
        self.sections = drawn;
        if let Some(roster) = &mut self.riders {
            roster.reserve(c, &self.lines);
        }
    }

    pub fn append(
        &mut self,
        focus: [f64; 3],
        time: f64,
        out: &mut Vec<GpuAgent>,
        people: Option<&Library>,
    ) {
        self.append_with_riders(focus, time, out, people, None);
    }

    pub fn append_with_riders(
        &mut self,
        focus: [f64; 3],
        time: f64,
        out: &mut Vec<GpuAgent>,
        people: Option<&Library>,
        anchors: Option<&std::cell::RefCell<Vec<eo_sim::activities::Attachment>>>,
    ) {
        let [x, z, _] = focus;
        self.refresh(cell(x, z));
        if !self.has_tracks {
            return;
        }
        let first = out.len();
        let near =
            |p: [f32; 3]| (p[0] as f64 - x).powi(2) + (p[2] as f64 - z).powi(2) < 186_f64.powi(2);
        out.extend(self.nearby.iter().filter(|a| near(a.pos)).copied());
        // A distant shadow at a streaming cut needs matching underground
        // sections. Station throats and daylight portals stay clear.
        out.extend(
            self.bore_joints
                .iter()
                .filter_map(|joint| joint.clipped(&self.nearby, near)),
        );
        let wear = u32::from(self.patina) << 8;
        for a in &mut out[first..] {
            a.clip |= wear;
            if a.clip & 255 == rail::SIGN && a.clip_phase >= 2. {
                let line = &self.lines[a.clip_phase as usize - 2];
                line.readouts.update_board(a, &line.service, time);
                a.clip_phase = line.r.direction as f32;
            }
        }
        let crowd = self.riders.as_ref().zip(people).map(|(r, lib)| {
            let mut frame = r.frame(lib, focus, time);
            frame.anchors = anchors;
            frame
        });
        if let Some(riders) = &crowd {
            riders.platforms(out);
        }
        let mask = self
            .route_cells
            .get(&cell(x, z))
            .copied()
            .unwrap_or_default();
        for (route, line) in self.lines.iter().enumerate() {
            if mask & (1 << route) == 0 {
                continue;
            }
            let retained = self.retained.filter(|id| id.route == route).map(|id| id.trip);
            for (trip, s) in timetable::movements(line, time, retained) {
                let [px, pz] = line.path.xz_at(s.distance);
                if (px - x).abs() > 286. || (pz - z).abs() > 286. {
                    continue;
                }
                for i in 0..line.cars.len() {
                    let mut car = line.car(s, i);
                    car.color = line.readouts.destination(trip, line.destination);
                    if near(car.pos) {
                        car.clip |= wear;
                        out.push(car);
                        if let Some(riders) = &crowd {
                            riders.onboard(car, line.tier(), route, trip, i, out);
                            if let Some(bays) = line.exchanges.get(i) {
                                riders.in_transit(car, bays, s.stop, trip, out);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Use the ride camera's departure and the same truck chord as the
    /// rendered car, including the reversed cab at the rear. A clip cannot
    /// switch to the next departure as its train reaches the terminal.
    pub(crate) fn clip_car(
        &self,
        line: &str,
        direction: u8,
        index: usize,
        time: f64,
        through: f64,
    ) -> Result<GpuAgent> {
        let l = self
            .lines
            .iter()
            .find(|l| l.r.line == line && l.r.direction == direction)
            .with_context(|| format!("unknown train service {line} direction {direction}"))?;
        anyhow::ensure!(
            index < l.cars.len(),
            "{line} direction {direction} has {} cars, requested zero-based car {index}",
            l.cars.len()
        );
        let service = &l.service;
        let anchor = if service.scheduled() {
            0
        } else {
            (service.offset / service.interval).floor().min(0.) as i64
        };
        let (trip, state) = service
            .trips(time)
            .find(|(trip, _)| *trip >= anchor)
            .with_context(|| {
                format!("no active {line} trip in direction {direction} at {time}s")
            })?;
        anyhow::ensure!(
            service.trips(through).any(|(id, _)| id == trip),
            "{line} direction {direction} trip {trip} ends before clip end at {through}s"
        );
        Ok(l.car(state, index))
    }

    pub(crate) fn held_platform(&self, time: f64) -> Option<(usize, usize)> {
        let id = self.retained?;
        let service = &self.lines[id.route].service;
        let (_, end) = service.trip_bounds(id.trip)?;
        (time > end).then(|| service.trip(end, id.trip).map(|s| (id.route, s.stop)))?
    }

    // The service calendar can report a nominal arrival while that train
    // is waiting behind the occupied terminal. Board only what is drawn.
    fn boarding_trips(&self, route: usize, time: f64) -> impl Iterator<Item = (i64, State)> + '_ {
        let retained = self.retained.filter(|t| t.route == route).map(|t| t.trip);
        self.lines[route].service.movements(time, retained)
    }

    pub fn release_train(&mut self, feet: DVec3, time: f64) {
        let Some(id) = self.retained else { return };
        let line = &self.lines[id.route];
        if line.service.trip(time, id.trip).is_some() {
            self.retained = None;
            return;
        }
        let radius = 195. + line.cars.iter().sum::<f64>() * 0.5;
        let visible = |s: State| {
            let [x, z] = line.path.xz_at(s.distance);
            (x - feet.x).hypot(z - feet.z) <= radius
        };
        if visible(line.sample_or_terminus(time, id.trip)) {
            return;
        }
        // The player may walk away alongside a waiting train. Release
        // only when neither the queued nor the scheduled poses would pop
        // into or out of this neighbourhood.
        let affected = |a, b| {
            line.service.movements(time, a).any(|(trip, s)| {
                visible(s) && !line.service.movements(time, b)
                    .any(|(other, t)| trip == other && s.distance == t.distance)
            })
        };
        if !affected(Some(id.trip), None) && !affected(None, Some(id.trip)) {
            self.retained = None;
        }
    }

    #[cfg(test)]
    pub fn view(&mut self, line: &str, direction: u8, time: f64, mode: u8) -> Option<(Vec3, Vec3)> {
        self.follow(line, direction, time, mode, &mut None)
    }

    pub fn follow(
        &mut self,
        line: &str,
        direction: u8,
        time: f64,
        mode: u8,
        selected: &mut Option<i64>,
    ) -> Option<(Vec3, Vec3)> {
        let (route, l) = self
            .lines
            .iter()
            .enumerate()
            .find(|(_, l)| l.r.line == line && l.r.direction == direction)?;
        let anchor = if l.service.scheduled() {
            0
        } else {
            (l.service.offset / l.service.interval).floor().min(0.) as i64
        };
        if selected.is_none() {
            *selected = l
                .service
                .trips(time)
                .find(|(trip, _)| *trip >= anchor)
                .map(|(trip, _)| trip);
        }
        self.retained = selected.map(|trip| passenger::Ticket {
            route,
            trip,
            car: 0,
        });
        let Some(s) = selected.map(|id| l.sample_or_terminus(time, id)) else {
            let p = l.point(l.service.calls[0].distance);
            return Some((
                (p + DVec3::new(3., 2., 3.)).as_vec3(),
                Vec3::new(-3., -1., -3.),
            ));
        };
        let car = l.car(s, 0);
        let center = Vec3::from(car.pos);
        let rot = Quat::from_array(car.rot);
        let (stop, _) = l.station(s.distance);
        let side = l.boarding(stop);
        let floor = [0.9906, 0.8636, 2.70][l.tier()];
        let (eye, dir) = match mode {
            0 => (
                center + rot * Vec3::new(0., floor + 1.50, if l.tier() == 1 { 2. } else { 0. }),
                rot * Vec3::new(0.53 * side, -0.09, 1.),
            ),
            1 => {
                let nose = l.cars[0] as f32 * 0.5;
                let ahead = s.distance + l.cars.iter().sum::<f64>() * 0.5 + 7.;
                let inside = l.path.underground(ahead);
                let across = if inside { 0.8 } else { 3.8 };
                let p = l.point(ahead).as_vec3()
                    + rot * Vec3::new(side * across, if inside { 2.25 } else { 3.8 }, 0.);
                (p, center + rot * Vec3::new(0., 1.65, nose) - p)
            }
            _ => {
                let at = l.service.calls[stop].distance;
                let forward = (l.point(at + 1.) - l.point(at - 1.))
                    .as_vec3()
                    .normalize_or(Vec3::Z);
                let lateral = Vec3::new(forward.z, 0., -forward.x);
                let p = l.point(at).as_vec3()
                    + lateral * side * 3.
                    + Vec3::Y * (1.62 + geo::platform(l.tier() == 0, l.tier() == 2)[1]);
                (p, center + Vec3::Y * 1.72 - p)
            }
        };
        Some((eye, dir))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_horizon_follows_only_a_clipped_tunnel_joint_in_both_directions() {
        let module = |model, z, length, reversed| GpuAgent {
            model,
            pos: [0., -15., z],
            rot: facing(if reversed { Vec3::NEG_Z } else { Vec3::Z }).to_array(),
            scale: 1.,
            steer: length / geo::LENGTH,
            speed: -0.13,
            clip_phase: 0.09,
            clip: rail::MODULE,
            anim: 1.,
            ..Default::default()
        };
        for reverse in [false, true] {
            let left = module(1, 181., 10., reverse);
            let right = module(1, 190., 8., !reverse);
            let mut upper = right;
            upper.pos[1] += 10.;
            let mut adjacent = right;
            adjacent.pos[0] = 6.;
            let platform = module(2, 172., 8., reverse);
            let open = module(3, 198., 8., reverse);
            let modules = [left, adjacent, platform, upper, open, right];
            let mut joints = vec![];
            let models = HashMap::from([(1, Horizon::Arch(4))]);
            BoreJoint::collect(&modules, &models, &mut joints);
            assert_eq!(joints.len(), 1);
            let cap = |focus: f32| joints[0].clipped(&modules, |p| (p[2] - focus).abs() < 186.);
            // Crossing the seam, standing on it or leaving the area entirely
            // must not put any solid object in the player's path.
            for z in [-100., 50., 181., 186., 190., 230., 500.] {
                assert!(cap(z).is_none());
            }
            for (eye, facing) in [(0., 1.), (372., -1.)] {
                let h = cap(eye).unwrap();
                assert_eq!(h.model, 4);
                assert_eq!(h.clip_phase, if reverse { -0.13 } else { 0.09 });
                let axis = Quat::from_array(h.rot) * Vec3::Z;
                assert!((axis.z - facing).abs() < 0.0001);
                let cut = Vec3::from(h.pos) + axis * (geo::LENGTH * 0.5 * h.steer);
                assert!(cut.distance(Vec3::new(0., -15., 186.)) < 0.0001);
            }
            BoreJoint::collect(&modules[..5], &models, &mut joints);
            assert!(joints.is_empty(), "the cut was a station or surface portal");

            let turn = Quat::from_rotation_y(0.19);
            let mut fork = right;
            fork.rot = (turn * Quat::from_array(right.rot)).to_array();
            fork.pos = (Vec3::new(0., -15., 186.) + turn * Vec3::Z * 4.).to_array();
            for order in [
                [left, right, fork],
                [fork, left, right],
                [right, fork, left],
            ] {
                BoreJoint::collect(&order, &models, &mut joints);
                assert!(joints.is_empty(), "an active junction must stay open");
            }
            let short = module(1, 186.0013, 0.0026, false);
            for order in [[left, short], [short, left]] {
                BoreJoint::collect(&order, &models, &mut joints);
                assert_eq!(joints.len(), 1, "retain a short cut at a platform limit");
            }
        }
    }

    #[test]
    fn train_horizon_at_montgomery_covers_the_cab_sightline_only_at_the_far_cut() {
        let mut net = passenger::tests::network();
        let bart = net
            .lines
            .iter()
            .find(|l| l.r.line == "BART")
            .unwrap()
            .models;
        let [neg, pos] = bart.hall_horizon.unwrap();
        let profiles = Horizon::profiles([bart; 3]);
        assert!(!profiles.contains_key(&bart.surface));
        let mission = bart
            .with_mission(0)
            .station_hall("16th Street Mission", "BART");
        assert!(!profiles.contains_key(&mission));
        // The recorded 42 s passenger view. A level ray over the driver's
        // desk used to see sky through the streamed end of the next hall.
        let eye = Vec3::new(1751.385, -13.992, -1424.527);
        let forward = Vec3::new(-0.705, 0., 0.700).normalize();
        let mut out = Vec::new();
        let focus = [eye.x as f64, eye.z as f64, 0.];
        net.horizon_models = None;
        net.append(focus, 42., &mut out, None);
        assert!(!out.iter().any(|m| m.model == pos || m.model == neg));
        net.horizon_models = Some(profiles);
        net.current = None;
        out.clear();
        net.append(focus, 42., &mut out, None);
        let mut hits = 0;
        for a in out.iter().filter(|m| m.model == pos || m.model == neg) {
            let inv = Quat::from_array(a.rot).conjugate();
            let origin = inv * (eye - Vec3::from(a.pos));
            let ray = inv * forward;
            let (sign, slope) = if a.model == pos {
                (1., a.clip_phase)
            } else {
                (-1., a.speed)
            };
            let z = sign * geo::LENGTH * 0.5 * a.steer;
            let t = (z + origin.x * slope - origin.z) / (ray.z - ray.x * slope);
            let hit = origin + ray * t;
            if t > 0. && hit.x.abs() < 1.6 {
                assert!((179.0..193.0).contains(&t));
                assert!((0.0..5.1).contains(&hit.y));
                assert!(ray.z * sign > 0.);
                hits += 1;
            }
        }
        assert_eq!(hits, 1, "expected one distant shadow along the track");
    }

    #[test]
    fn train_bay_light_preserves_travel_through_wrap_and_reversed_cab() {
        let period = f64::from(geo::LENGTH);
        let phase = |at: f64| f64::from(Line::lamp_phase(at) >> 21) * (period / 2048.);
        for origin in [-53.34, -0.01, 0., 7.99, 14658.762] {
            for heading in [-1., 1.] {
                // A seat four metres from each end of a reversed pair
                // crosses the same lamp, including either side of zero.
                let a = (phase(origin) + heading * 4.).rem_euclid(period);
                let b = phase(origin + heading * 4.);
                assert!((a - b).abs() < 0.004);
            }
            for step in [0.016, 0.132, 3.997] {
                let travel = (phase(origin + step) - phase(origin)).rem_euclid(period);
                assert!((travel - step).abs() < 0.004);
            }
        }
    }

    /// Compare the strip actually sent to the shader with the world-space
    /// door transforms, including the rear cab, on both sides of each island.
    fn check_boarding_marks(line: &Line) {
        let mut modules = vec![];
        for i in 0..line.path.d.len() - 1 {
            line.modules(i, &mut modules, None);
        }
        modules.retain(|m| m.clip & 255 == rail::MODULE && m.color & 0xffc0_0000 == 0xff40_0000);
        for (stop, call) in line.service.calls.iter().enumerate() {
            let name = &line.r.stops[stop].name;
            if name == "Embarcadero" {
                continue; // Standalone deck built by eo-landmarks.
            }
            let dwell = State {
                distance: call.distance,
                stop,
                speed: 0.,
                doors: 1.,
            };
            for i in 0..line.cars.len() {
                let car = line.car(dwell, i);
                let rot = Quat::from_array(car.rot);
                let layout =
                    eo_player::rail::Layout::for_car(0, i == 0 || i + 1 == line.cars.len());
                for &z in layout.doors() {
                    let opening = Vec3::from(car.pos)
                        + rot * Vec3::new(car.clip_phase * 1.6002, 0.9906, z as f32);
                    let aligned = modules.iter().any(|m| {
                        let p = Quat::from_array(m.rot).conjugate() * (opening - Vec3::from(m.pos));
                        (p.x - 1.6002).abs() < 0.25
                            && p.z.abs() < 0.5 * geo::LENGTH * m.steer + 0.05
                            && [0, 11].iter().any(|&bit| {
                                let mark = (((m.color >> bit) & 2047) as f32 - 1024.) * 0.008;
                                (mark - p.z).abs() < 0.02
                            })
                    });
                    assert!(
                        aligned,
                        "unaligned {name}, way {}, car {i}, door {z}, local threshold {:?}",
                        line.r.direction,
                        modules
                            .iter()
                            .map(|m| Quat::from_array(m.rot).conjugate()
                                * (opening - Vec3::from(m.pos)))
                            .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
                    );
                }
            }
        }
    }

    #[test]
    fn train_feed_follows_both_platforms_and_streams_between_stations() {
        let mut lib = Library::default();
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let models = rail::install(&mut lib, &root, None, true).unwrap();
        let b = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let datum = Datum::from_deck(&b);
        let mut train = Network::from_routes(
            &mut lib,
            Ground::Flat,
            models,
            routes().unwrap(),
            &datum,
            None,
            false,
        )
        .unwrap();
        for line in &train.lines {
            if line.r.line == "BART" {
                let header =
                    lib.materials[(line.destination & 0xffffff) as usize].params[3] as usize;
                assert_ne!(header, 0);
                check_boarding_marks(line);
                let lcd = lib.materials[header];
                assert_eq!(lcd.params[0] as u32, models[0].system_map);
                assert_eq!(lcd.params[1] as usize, line.r.stops.len());
                for (i, stop) in line.r.stops.iter().enumerate() {
                    let call = &line.service.calls[i];
                    let record = lib.materials[header + i + 1];
                    if rail::mission_index(&stop.name).is_some() {
                        let title = lib.materials[(line.signs[i] & 0xffffff) as usize];
                        let guide = lib.materials[title.params[3] as usize];
                        assert_eq!(guide.params[3] as u32, models[0].system_map);
                    }
                    let [x, y] = rail::station_pixel(&stop.name).unwrap();
                    assert_eq!(
                        record.base,
                        [(line.signs[i] & 0xffffff) as f32, x as f32, y as f32, 0.]
                    );
                    let display = |t, car| (line.car(line.service.at(t), car).clip >> 12) & 255;
                    for car in [0, 1, 5] {
                        assert_eq!(display(call.arrival + 0.1, car), i as u32 * 32);
                        if let Some(next) = line.service.calls.get(i + 1) {
                            let code = display(next.arrival - 2., car);
                            assert_eq!(code / 32, i as u32);
                            assert_eq!((code + 31) / 32, i as u32 + 1);
                        }
                    }
                }
            }
            let half = line.cars.iter().sum::<f64>() * 0.5;
            assert!(line.service.calls[0].distance >= half);
            assert!(
                line.service.calls.last().unwrap().distance + half
                    <= line.path.d.last().unwrap() + 1e-6
            );
            if line.r.line == "Caltrain" {
                let at = line.service.calls[0].distance;
                assert!((line.point(at).y - f64::from(geo::CALTRAIN_RAIL_HEIGHT)).abs() < 1e-6);
            }
            let [edge, _, width] = geo::platform(line.tier() == 0, line.tier() == 2);
            for (stop, fit) in line.r.stops.iter().zip(&line.platform_fits) {
                assert_eq!(fit.position(edge), edge);
                if stop.name == "Folsom" || stop.name == "San Francisco 4th & King Street" {
                    assert!(fit.position(edge + width) < 3.82 && fit.position(edge + width) > 3.);
                    assert_ne!(fit.bits(), 0);
                }
            }
        }
        let mut out = vec![];
        train.place_entrances(&b.wells).unwrap();
        assert_eq!(train.entrances.len(), 6);
        for (w, a) in b.wells.iter().zip(&train.entrances) {
            let end = Vec3::from(a.pos)
                + Quat::from_array(a.rot) * Vec3::Z * (a.steer * rail::ENTRANCE_LENGTH);
            let [x, z] = w.xz(w.open, 0.);
            assert!(end.distance(Vec3::new(x as f32, w.top_y as f32, z as f32)) < 0.001);
            assert_eq!(a.model, models[0].entrance);
        }
        for r in routes().unwrap() {
            for mode in 0..=2 {
                let (eye, direction) = train.view(&r.line, r.direction, 5., mode).unwrap();
                assert!(eye.is_finite() && direction.is_finite() && direction.length() > 0.);
            }
        }
        train.append([datum.origin[0], datum.origin[1], 0.], 5., &mut out, None);
        assert_eq!(
            out.iter()
                .filter(|a| a.clip & 255 == rail::ENTRANCE)
                .count(),
            b.wells.len()
        );
        let cars: Vec<_> = out.iter().filter(|a| a.clip & 255 == rail::CAR).collect();
        for (index, facing) in [(0, 1.), (5, -1.)] {
            let target = train.clip_car("BART", 0, index, 5., 30.).unwrap();
            assert_eq!(target.steer, facing);
            assert!(
                cars.iter()
                    .any(|a| a.pos == target.pos && a.rot == target.rot)
            );
        }
        let moving = train.clip_car("BART", 0, 0, 30., 31.).unwrap();
        let (ride, _) = train.view("BART", 0, 30., 0).unwrap();
        let standing = Vec3::from(moving.pos) + Quat::from_array(moving.rot) * Vec3::Y * 2.4906;
        assert!(moving.speed > 0. && standing.distance(ride) < 0.001);
        assert!(train.clip_car("unknown", 0, 0, 5., 6.).is_err());
        assert!(train.clip_car("BART", 0, 6, 5., 6.).is_err());
        assert!(train.clip_car("BART", 0, 0, 5., 1e6).is_err());
        for (m, expected, y) in [(models[0], 6, datum.bart), (models[1], 2, datum.muni)] {
            let stopped: Vec<_> = cars
                .iter()
                .filter(|a| (a.model == m.cab || a.model == m.coach) && a.speed == 0.)
                .collect();
            assert_eq!(stopped.len(), expected);
            for car in stopped {
                assert_eq!(
                    car.clip_phase, car.steer,
                    "only the island side opens, including the flipped rear cab"
                );
                assert!((car.pos[1] as f64 - y).abs() < 0.03);
            }
        }
        let (eye, _) = train.view("T", 0, 5., 0).unwrap();
        out.clear();
        train.append([eye.x as f64, eye.z as f64, 0.], 5., &mut out, None);
        assert!(out.iter().any(|a| a.model == models[1].vault));
        assert!(out.iter().any(|a| a.model == models[1].bore));
        assert!(out.iter().any(|a| a.model == models[1].board));
        assert!(out.iter().all(|a| a.model != models[0].cab));
        let once = out.clone();
        out.clear();
        train.append([eye.x as f64, eye.z as f64, 0.], 5., &mut out, None);
        assert_eq!(once, out);
        out.clear();
        train.append([50000., 50000., 0.], 5., &mut out, None);
        assert!(out.is_empty());
        // Check the same placement in both directions with the shared
        // Central Subway islands and their distinct hall and access meshes.
        let mut active = Network::from_routes(
            &mut lib,
            Ground::Flat,
            models,
            routes().unwrap(),
            &datum,
            None,
            true,
        )
        .unwrap();
        let central = models[1].with_central_subway();
        let mission = models[0].with_mission(0);
        let bart = active
            .lines
            .iter()
            .find(|l| l.r.line == "BART" && l.r.direction == 0)
            .unwrap();
        let calls: Vec<_> = bart
            .r
            .stops
            .iter()
            .zip(&bart.service.calls)
            .filter(|(s, _)| rail::mission_index(&s.name).is_some())
            .map(|(s, c)| {
                (
                    s.name.clone(),
                    bart.point(c.distance),
                    c.arrival - bart.service.offset,
                )
            })
            .collect();
        assert_eq!(calls.len(), 2);
        for (name, p, arrival) in calls {
            let board = mission.station_board(&name, 0);
            // The same streamed instance must update without a tile change.
            for (dt, minutes) in [(-30., 1.), (5., 0.), (32., 3.)] {
                out.clear();
                active.append([p.x, p.z, 0.], arrival + dt, &mut out, None);
                assert!(
                    out.iter()
                        .any(|a| a.model == board && a.speed == minutes && a.clip_phase == 0.),
                    "{name} at {dt}s"
                );
            }
        }
        let line = active
            .lines
            .iter()
            .find(|l| l.r.line == "T" && l.r.direction == 0)
            .unwrap();
        let sites: Vec<_> = line
            .r
            .stops
            .iter()
            .filter_map(|s| {
                let d = line.path.d[s.index];
                line.path
                    .underground(d)
                    .then(|| (s.name.clone(), line.point(d)))
            })
            .collect();
        assert_eq!(sites.len(), 3);
        for (name, p) in sites {
            out.clear();
            active.append([p.x, p.z, 0.], 5., &mut out, None);
            let hall = central.station_hall(&name, "T");
            assert!(out.iter().any(|a| a.model == hall));
            assert!(out.iter().any(|a| a.model == models[1].bore));
            for j in [-1, 0, 1] {
                let board = central.station_board(&name, j);
                assert_eq!(
                    out.iter().filter(|a| a.model == board).count(),
                    2,
                    "{name}, {j}"
                );
            }
            assert!(
                out.iter()
                    .filter(|a| a.model == hall)
                    .all(|a| (a.pos[1] - p.y as f32).abs() < 0.01)
            );
        }
    }
}
