//! Passenger rail. The fixed-step simulation's display time drives the cars,
//! doors and ride camera. Only near sections of the mapped ways are instanced.
use anyhow::{Context, Result};
use eo_agents::{
    GpuAgent,
    feed::Ground,
    library::Library,
    rail::{self, Models, lrv4},
    rail_geometry as geo,
};
use eo_landmarks::trains::{Alignment, Datum, Route, routes};
use eo_sim::rail::{Service, State};
use glam::{DVec3, Quat, Vec3};
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

mod approaches;
mod riders;
mod signs;
mod terminal;

fn asked(name: &str) -> Option<bool> {
    crate::last_switch_in(&std::env::args().collect::<Vec<_>>(), name)
}

fn switch(name: &str) -> bool {
    asked(name).unwrap_or(true)
}

/// Resolve the same default-on controls as the train builder, before
/// process-wide startup. A rider gesture needs both a train and a rider.
pub(crate) fn launch_options(raw: &[String], subway: bool) -> impl Iterator<Item = (&'static str, bool)> + use<> {
    let selected = |name| crate::last_switch_in(raw, name).unwrap_or(true);
    let trains = subway && selected("trains");
    let riders = trains && selected("rail-riders");
    let service = [
        "trains-cache", "central-subway", "rail-terminal", "rail-entrances", "rail-cabin",
        "rail-destinations", "mission-stations", "rail-information", "rail-glazing", "train-patina",
    ].map(|name| (name, trains && selected(name)));
    service.into_iter().chain([
        ("trains", trains), ("rail-riders", riders), ("rail-gestures", riders && selected("rail-gestures")),
        ("muni-lrv4", trains && crate::last_switch_in(raw, "muni-lrv4") == Some(true)),
    ])
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    eo_landmarks::features::subway() && *ON.get_or_init(|| switch("trains"))
}

pub(crate) fn riders_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && *ON.get_or_init(|| switch("rail-riders"))
}

/// (`--platform-riders`, off by default) More riders waiting on station
/// platforms, at the hour's level (subway_life.rs `peak_waiting_places`).
pub(crate) fn platform_riders() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked("platform-riders").unwrap_or(false))
}

static HOUR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(12.0f32.to_bits());

/// The drawn hour of day, for how many riders wait.
pub(crate) fn set_hour(hour: f64) {
    HOUR.store((hour as f32).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn hour() -> f64 {
    f64::from(f32::from_bits(HOUR.load(std::sync::atomic::Ordering::Relaxed)))
}

/// A train this far over or under the player, m, is no body: a bore under the street, a deck
/// over it. Estimate, more than a car can fall in the frames it takes to get one.
const LEVEL_M: f64 = 10.;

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
    cabin_light: bool,
    passenger_info: bool,
    glazing: bool,
    mission_service: Option<usize>,
    platform_fits: Vec<PlatformFit>,
    exchanges: Vec<Vec<riders::Exchange>>,
    cars: Vec<f64>,
    /// (`--muni-lrv4`) The textured light rail car and its own dimensions.
    lrv4: bool,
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
            && let Some(next) = self.service.calls.get(state.stop + 1)
        {
            let fraction = (state.distance - here) / (next.distance - here);
            (fraction * 32.).round().clamp(1., 31.) as u32
        } else {
            0
        };
        ((state.stop as u32 * 32) + progress) << 12
    }

    fn car(&self, state: State, i: usize) -> GpuAgent {
        // Midpoint of the truck centres. Each car takes its own chord of
        // the curve, so a long consist wraps around a bend.
        let length = self.cars[i];
        let s = state.distance + self.cars.iter().sum::<f64>() * 0.5
            - self.cars[..i].iter().sum::<f64>()
            - length * 0.5;
        let truck = if self.lrv4 {
            f64::from(lrv4::TRUCK)
        } else {
            length * 0.32
        };
        let a = self.point(s - truck);
        let b = self.point(s + truck);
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
                // a line runs one way (the way back is another line), so car 0 leads
                | if i == 0 { rail::LEAD } else { 0 }
                | self.display_position(state)
                | (u32::from(self.glazing) << 20)
                | if self.cabin_light {
                    rail::CABIN_LIGHT | ((self.tier() as u32) << 10)
                } else {
                    0
                },
            anim: self.lighting(s),
            // Its magnitude turns the wheelsets that the model marks.
            steer: if self.lrv4 {
                let round = std::f64::consts::TAU * f64::from(lrv4::WHEEL_RADIUS);
                flip * (1. + (f64::from(flip) * s / round).rem_euclid(1.) as f32)
            } else {
                flip
            },
            clip_phase: state.doors as f32 * self.boarding(state.stop) * flip,
            speed: state.speed as f32,
            ..Default::default()
        }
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
            color: if embedded && !tunnel {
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

pub struct Network {
    lines: Arc<[Line]>,
    // Only compact references to source ways live in the index. Retain a
    // bounded neighbourhood of transforms while the camera stays in a tile.
    tiles: Arc<HashMap<Cell, Vec<(usize, usize)>>>,
    current: Option<Cell>,
    nearby: Vec<GpuAgent>,
    // Per way in the current neighbourhood, its range in `nearby`.
    // None for ways whose rider places must be rebuilt before reservation.
    sections: HashMap<(usize, usize), Option<std::ops::Range<usize>>>,
    entrances: Vec<GpuAgent>,
    terminal: Arc<[eo_landmarks::trains::TerminalIsland]>,
    has_tracks: bool,
    patina: bool,
    riders: Option<riders::Roster>,
    bodies: Arc<HashMap<u32, (Vec3, Vec3)>>,
    /// (`--train-boarding`) each car model's inside, for the body that walks in.
    shells: Arc<HashMap<u32, Arc<eo_player::train_cab::CarShell>>>,
}

/// (`--solid-traffic`) The low and high corners over the rail of each model a train's car is
/// drawn with, m, from its own mesh: the box a road vehicle hits.
fn bodies(lib: &Library, models: &[Models]) -> HashMap<u32, (Vec3, Vec3)> {
    models.iter().flat_map(|m| [m.cab, m.coach]).filter_map(|m| Some((m, lib.vehicle_chassis_bounds(m)?))).collect()
}

/// (`--train-boarding`) Each car model's inside, read off its own near mesh.
fn shells(lib: &Library, models: &[Models]) -> HashMap<u32, Arc<eo_player::train_cab::CarShell>> {
    models
        .iter()
        .flat_map(|m| [m.cab, m.coach])
        .filter_map(|m| Some((m, Arc::new(eo_player::train_cab::CarShell::from_triangles(rail::car_triangles(lib, m))?))))
        .collect()
}

impl Network {
    pub fn load(
        lib: &mut Library,
        root: &Path,
        cache: Option<&Path>,
        ground: Ground,
    ) -> Result<Self> {
        let (datum, wells) =
            crate::subway_life::rail_station().context("missing Embarcadero rail datum")?;
        let data = routes()?;
        let mut models = rail::install(lib, root, cache, !switch("trains-cache"))?;
        // Off until matched captures exist. Off reads none of its files.
        if asked("muni-lrv4") == Some(true) {
            let car = lrv4::install(lib, root, cache, !switch("trains-cache"))?;
            (models[1].cab, models[1].coach) = (car, car);
        }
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
            network.terminal = eo_landmarks::trains::terminal_islands()?.into();
        }
        if switch("rail-entrances") {
            network.place_entrances(&wells)?;
        }
        Ok(network)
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
        let mut tiles = HashMap::<Cell, Vec<(usize, usize)>>::new();
        let mut seen = HashSet::new();
        let mut labels = HashMap::new();
        let bodies = bodies(lib, &models);
        let shells = if eo_player::train_cab::on() { shells(lib, &models) } else { HashMap::new() };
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
            let lrv4 = tier == 1 && Some(models[1].cab) == lrv4::id(lib);
            let cars = match tier {
                0 => vec![21.336; 6],
                2 => vec![27.495, 25.11, 25.11, 25.11, 25.11, 25.11, 27.495],
                _ => vec![
                    if lrv4 { lrv4::LENGTH } else { 22.87 };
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
                if !seen.insert((tier, key(w[0]), key(w[1]))) {
                    continue;
                }
                let [x, z] = path.xz[i];
                let [u, v] = path.xz[i + 1];
                let lo = cell(x.min(u), z.min(v));
                let hi = cell(x.max(u), z.max(v));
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
                cabin_light,
                passenger_info,
                glazing,
                mission_service: (r.line == "BART" && mission && passenger_info)
                    .then_some(lines.len()),
                platform_fits: vec![],
                exchanges: vec![],
                cars,
                lrv4,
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
            lines: lines.into(),
            tiles: Arc::new(tiles),
            current: None,
            nearby: vec![],
            sections: HashMap::new(),
            entrances: vec![],
            terminal: Arc::default(),
            has_tracks: false,
            patina: switch("train-patina"),
            riders,
            bodies: Arc::new(bodies),
            shells: Arc::new(shells),
        })
    }

    /// A seek can cross town. Rebuild visibility and reservations at its
    /// first cell without moving the paused game's riders or reloading art.
    pub(crate) fn for_shot(&self) -> Self {
        Self {
            lines: self.lines.clone(),
            tiles: self.tiles.clone(),
            current: None,
            nearby: vec![],
            sections: HashMap::new(),
            entrances: self.entrances.clone(),
            terminal: self.terminal.clone(),
            has_tracks: false,
            patina: self.patina,
            riders: self.riders.as_ref().map(riders::Roster::for_shot),
            bodies: self.bodies.clone(),
            shells: self.shells.clone(),
        }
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
        self.append_with_riders(focus,time,out,people,None);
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
        if eo_render::room_base::asked() || eo_render::true_sources::on() {
            eo_render::room_base::set_moving("trains", vec![]);
            eo_render::room_base::set_moving_lamps("trains", vec![]);
        }
        if !self.has_tracks {
            return;
        }
        let first = out.len();
        let near =
            |p: [f32; 3]| (p[0] as f64 - x).powi(2) + (p[2] as f64 - z).powi(2) < 186_f64.powi(2);
        out.extend(self.nearby.iter().filter(|a| near(a.pos)).copied());
        let wear = u32::from(self.patina) << 8;
        for a in &mut out[first..] {
            a.clip |= wear;
            if a.clip & 255 == rail::SIGN && a.clip_phase >= 2. {
                let line = &self.lines[a.clip_phase as usize - 2];
                a.speed = line.service.arrival_minutes(time, a.speed as usize) as f32;
                a.clip_phase = line.r.direction as f32;
            }
        }
        let crowd = self
            .riders
            .as_ref()
            .zip(people)
            .map(|(r, lib)| {
                let mut frame = r.frame(lib, focus, time);
                frame.anchors = anchors;
                frame
            });
        if let Some(riders) = &crowd {
            riders.platforms(out);
        }
        // (`--interior-light`) the light rail cars near the eye: rooms with lamps
        let mut cars = Vec::new();
        for (route, line) in self.lines.iter().enumerate() {
            for (trip, s) in line.service.trips(time) {
                let [px, pz] = line.path.xz_at(s.distance);
                if (px - x).abs() > 286. || (pz - z).abs() > 286. {
                    continue;
                }
                for i in 0..line.cars.len() {
                    let mut car = line.car(s, i);
                    if near(car.pos) {
                        car.clip |= wear;
                        out.push(car);
                        if line.lrv4 && (car.pos[0] as f64 - x).hypot(car.pos[2] as f64 - z) < CARS_LIT_M {
                            cars.push(car);
                        }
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
        if eo_render::room_base::asked() || eo_render::true_sources::on() {
            publish_cars(&cars);
        }
    }

    /// (`--solid-traffic`) The cars within a step's reach of `focus` as boxes, each on the
    /// chord it is drawn on at `time` and moving along it.
    pub fn solid_boxes(&self, focus: DVec3, time: f64) -> impl Iterator<Item = eo_player::moving_solids::TrainBox> + '_ {
        const REACH: f64 = eo_player::world::STEP_RADIUS_M;
        self.lines.iter().enumerate().flat_map(move |(route, line)| {
            let half_train = line.cars.iter().sum::<f64>() * 0.5;
            let near = move |x: f64, z: f64, reach: f64| (x - focus.x).hypot(z - focus.z) < reach;
            line.service.trips(time)
                .filter(move |(_, s)| {
                    let [x, z] = line.path.xz_at(s.distance);
                    near(x, z, REACH + half_train)
                })
                .flat_map(move |(trip, s)| {
                    (0..line.cars.len()).filter_map(move |i| {
                        let car = line.car(s, i);
                        let rail = Vec3::from(car.pos);
                        if !near(rail.x.into(), rail.z.into(), REACH) || (f64::from(rail.y) - focus.y).abs() > LEVEL_M {
                            return None;
                        }
                        let rotation = Quat::from_array(car.rot);
                        let &(low, high) = self.bodies.get(&car.model)?;
                        Some(eo_player::moving_solids::TrainBox {
                            id: (route as u64) << 48 | (trip as u64 & 0xff_ffff_ffff) << 8 | i as u64,
                            centre: rail + rotation * ((low + high) * 0.5),
                            rotation,
                            half: (high - low) * 0.5,
                            // the rear cab is drawn turned about; only the sign says so, the
                            // size turns the textured car's wheels (`car`)
                            velocity: rotation * Vec3::Z * (car.steer.signum() * car.speed),
                        })
                    })
                })
        })
    }

    /// (`--train-boarding`) The cars about `focus` as they are drawn at `time`,
    /// with their insides and doors (`eo_player::train_cab`).
    pub fn cars_about(&self, focus: DVec3, time: f64) -> Vec<eo_player::train_cab::CarPose> {
        const REACH: f64 = 40.0;
        let mut out = vec![];
        for (route, line) in self.lines.iter().enumerate() {
            let half_train = line.cars.iter().sum::<f64>() * 0.5;
            let near = |x: f64, z: f64, reach: f64| (x - focus.x).hypot(z - focus.z) < reach;
            for (trip, s) in line.service.trips(time) {
                let [x, z] = line.path.xz_at(s.distance);
                if !near(x, z, REACH + half_train) {
                    continue;
                }
                for i in 0..line.cars.len() {
                    let car = line.car(s, i);
                    let rail = Vec3::from(car.pos);
                    let Some(shell) = self.shells.get(&car.model) else { continue };
                    if !near(rail.x.into(), rail.z.into(), REACH) || (f64::from(rail.y) - focus.y).abs() > LEVEL_M {
                        continue;
                    }
                    out.push(eo_player::train_cab::CarPose {
                        id: (route as u64) << 48 | (trip as u64 & 0xff_ffff_ffff) << 8 | i as u64,
                        shell: shell.clone(),
                        origin: rail.as_dvec3(),
                        rotation: Quat::from_array(car.rot).as_dquat().normalize(),
                        doors: car.clip_phase,
                        speed: car.speed,
                    });
                }
            }
        }
        out
    }

    /// The one car `id` (as `cars_about` numbers them) at `time`, wherever it then is.
    pub fn car_by_id(&self, id: u64, time: f64) -> Option<eo_player::train_cab::CarPose> {
        let (route, trip, i) = ((id >> 48) as usize, (id >> 8) & 0xff_ffff_ffff, (id & 0xff) as usize);
        let line = self.lines.get(route)?;
        let (_, s) = line.service.trips(time).find(|(t, _)| (*t as u64 & 0xff_ffff_ffff) == trip)?;
        if i >= line.cars.len() {
            return None;
        }
        let car = line.car(s, i);
        Some(eo_player::train_cab::CarPose {
            id,
            shell: self.shells.get(&car.model)?.clone(),
            origin: Vec3::from(car.pos).as_dvec3(),
            rotation: Quat::from_array(car.rot).as_dquat().normalize(),
            doors: car.clip_phase,
            speed: car.speed,
        })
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
        let anchor = (service.offset / service.interval).floor().min(0.) as i64;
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

    pub fn view(&self, line: &str, direction: u8, time: f64, mode: u8) -> Option<(Vec3, Vec3)> {
        let l = self
            .lines
            .iter()
            .find(|l| l.r.line == line && l.r.direction == direction)?;
        // Follow the trip selected at world time zero until its terminal,
        // even if a new train starts behind it during the ride.
        let anchor = (l.service.offset / l.service.interval).floor().min(0.) as i64;
        let Some((_, s)) = l.service.trips(time).find(|(trip, _)| *trip >= anchor) else {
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
        let eye = match l.tier() {
            1 if l.lrv4 => lrv4::EYE,
            1 => 2.,
            _ => 0.,
        };
        let (eye, dir) = match mode {
            0 => (
                center + rot * Vec3::new(0., floor + 1.50, eye),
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

    /// (`--solid-traffic`) The boxes a car hits are where the cars are drawn, and move as they do.
    #[test]
    fn solid_boxes_follow_the_drawn_cars() {
        let mut lib = Library::default();
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let models = rail::install(&mut lib, &root, None, true).unwrap();
        let b = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let rail = Network::from_routes(&mut lib, Ground::Flat, models, routes().unwrap(), &Datum::from_deck(&b), None, false).unwrap();
        // each box is what the asset's own maker measured, and grows with the mesh
        let made: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("public/assets/trains/trains.provenance.json")).unwrap()).unwrap();
        let t = Instant::now();
        let own = bodies(&lib, &models);
        let took = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(own, *rail.bodies);
        for (&model, &(low, high)) in &own {
            let name = lib.meta.model_names[model as usize].strip_prefix("rail-").unwrap();
            let corner = |key: &str| Vec3::from_array(serde_json::from_value(made["models"][name][key].clone()).unwrap());
            println!("{name}: {low} to {high} m, measured {} to {}", corner("min"), corner("max"));
            assert!((low - corner("min")).abs().max_element() < 0.02 && (high - corner("max")).abs().max_element() < 0.02);
        }
        println!("{} bodies measured in {took:.2} ms", own.len());
        lib.vertices.iter_mut().for_each(|v| v.pos = v.pos.map(|x| x * 1.5));
        let larger = bodies(&lib, &models);
        assert!(own.len() == 5 && own.iter().all(|(m, b)| (larger[m].1 - larger[m].0).distance((b.1 - b.0) * 1.5) < 1e-3));
        let (mut seen, mut moving) = ([0; 3], 0);
        for line in rail.lines.iter() {
            for time in [30., 95., 400.] {
                let Some((_, s)) = line.service.trips(time).next() else { continue };
                let car = line.car(s, 0);
                let focus = Vec3::from(car.pos).as_dvec3();
                let boxes: Vec<_> = rail.solid_boxes(focus, time).collect();
                let lead = boxes.iter().find(|b| (b.centre - Vec3::from(car.pos)).length() < 3.).expect("the car at the focus");
                let up = lead.rotation * Vec3::Y;
                assert!((lead.centre - up * lead.half.y - Vec3::from(car.pos)).length() < 1e-3);
                assert_eq!(lead.half.z * 2., line.cars[0] as f32);
                assert!(boxes.iter().all(|b| (b.centre.as_dvec3() - focus).with_y(0.).length() < eo_player::world::STEP_RADIUS_M + 1.));
                let mut ids: Vec<_> = boxes.iter().map(|b| b.id).collect();
                ids.sort_unstable();
                ids.dedup();
                assert_eq!(ids.len(), boxes.len());
                // a tenth of a second on, each is where its velocity says
                for next in rail.solid_boxes(focus, time + 0.1) {
                    let Some(b) = boxes.iter().find(|b| b.id == next.id) else { continue };
                    let gap = (b.centre + b.velocity * 0.1 - next.centre).length();
                    assert!(gap < 0.15, "{} {time}: {gap} m off at {} m/s", line.r.line, b.velocity.length());
                    moving += usize::from(b.velocity.length() > 1.);
                }
                seen[line.tier()] += boxes.len();
            }
        }
        let t = Instant::now();
        let mut n = 0;
        for k in 0..1000 {
            n += rail.solid_boxes(DVec3::new(50000., 0., 50000.), k as f64).count();
        }
        println!("boxes by kind {seen:?}, {moving} moving; {:.2} us a frame with no train near", t.elapsed().as_secs_f64() * 1e3);
        assert!(n == 0 && moving > 10 && seen.iter().all(|&n| n > 0));
    }

    /// (`--muni-lrv4 --solid-traffic`) The installed textured car's box spans the drawn car and
    /// moves at the train's speed, front and rear car alike, however far its wheels have turned.
    /// Where the track bends, a box is as far off its straight step as the plain car's, no more.
    #[test]
    fn solid_boxes_move_with_the_textured_car() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let b = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let datum = Datum::from_deck(&b);
        let network = |textured: bool| {
            let mut lib = Library::default();
            let mut models = rail::install(&mut lib, &root, None, true).unwrap();
            if textured {
                let car = lrv4::install(&mut lib, &root, None, true).unwrap();
                (models[1].cab, models[1].coach) = (car, car);
            }
            (Network::from_routes(&mut lib, Ground::Flat, models, routes().unwrap(), &datum, None, false).unwrap(), models[1].cab)
        };
        const TRIP: u64 = 0xff_ffff_ffff;
        // How far the boxes of the Muni lines' cars are off after a tenth of a second, at worst, m.
        let follow = |rail: &Network| {
            let (mut worst, mut moving, mut rear, mut turned) = (0.0f32, 0, 0, 0.0f32);
            for (route, line) in rail.lines.iter().enumerate().filter(|(_, l)| l.tier() == 1) {
                for k in 0..60 {
                    let time = 30. + f64::from(k) * 1.7;
                    let Some((trip, s)) = line.service.trips(time).next() else { continue };
                    let focus = Vec3::from(line.car(s, 0).pos).as_dvec3();
                    let boxes: Vec<_> = rail.solid_boxes(focus, time).collect();
                    for own in boxes.iter().filter(|b| b.id >> 48 == route as u64 && (b.id >> 8) & TRIP == trip as u64 & TRIP) {
                        assert!((own.velocity.length() - s.speed as f32).abs() < 1e-3, "{} at {} m/s", own.velocity.length(), s.speed);
                    }
                    for next in rail.solid_boxes(focus, time + 0.1) {
                        let Some(b) = boxes.iter().find(|b| b.id == next.id) else { continue };
                        worst = worst.max((b.centre + b.velocity * 0.1 - next.centre).length());
                        if b.velocity.length() > 5. {
                            assert!(b.velocity.dot(next.centre - b.centre) > 0., "{} {time}: the box runs backwards", line.r.line);
                            moving += 1;
                            rear += usize::from(b.id & 0xff > 0);
                        }
                    }
                    turned = turned.max(line.car(s, 0).steer);
                }
            }
            (worst, moving, rear, turned)
        };
        let ((plain, _), (rail, car)) = (network(false), network(true));
        let &(low, high) = rail.bodies.get(&car).expect("a box for the textured car");
        assert!((f64::from(high.z - low.z) - lrv4::LENGTH).abs() < 0.7, "{low} to {high}");
        assert!(low.y.abs() < 0.05 && (2.6..3.2).contains(&(high.x - low.x)), "{low} to {high}");
        let (was, is) = (follow(&plain), follow(&rail));
        println!("textured car {low} to {high} m; worst step, moving boxes, of rear cars, wheels: plain {was:?}, textured {is:?}");
        assert!(is.0 < was.0 + 0.03, "{} m off, the plain car {} m", is.0, was.0);
        assert!(is.1 > 20 && is.2 > 0 && is.3 > 1.8 && was.3 == 1.);
    }

    /// The switch changes the dimensions of the Muni lines alone, and only
    /// when the textured car is the fleet's own.
    #[test]
    fn train_lines_take_the_textured_cars_dimensions_only_with_its_model() {
        assert_eq!(asked("muni-lrv4"), None);
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let b = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let datum = Datum::from_deck(&b);
        // A library of its own for each: a network adds its sign rows to it.
        let network = |textured: bool| {
            let mut lib = Library::default();
            let mut models = rail::install(&mut lib, &root, None, true).unwrap();
            assert_eq!(lrv4::id(&lib), None);
            if textured {
                let car = lib.models.len() as u32;
                lib.models.push(lib.models[models[1].cab as usize]);
                lib.meta.model_names.push(format!("rail-{}", lrv4::NAME));
                assert_eq!(lrv4::id(&lib), Some(car));
                (models[1].cab, models[1].coach) = (car, car);
            }
            let data = routes().unwrap();
            Network::from_routes(&mut lib, Ground::Flat, models, data, &datum, None, false).unwrap()
        };
        let (plain, textured) = (network(false), network(true));
        for (old, new) in plain.lines.iter().zip(textured.lines.iter()) {
            assert!(!old.lrv4);
            assert_eq!(new.lrv4, new.tier() == 1);
            if !new.lrv4 {
                assert_eq!(old.cars, new.cars);
                let state = new.service.at(30.);
                assert_eq!(old.car(old.service.at(30.), 0), new.car(state, 0));
                continue;
            }
            assert_eq!(old.cars, vec![22.87; new.cars.len()]);
            assert_eq!(new.cars, vec![lrv4::LENGTH; old.cars.len()]);
            // The rear cab faces back, so its wheels turn the other way.
            for i in 0..new.cars.len() {
                let flip = if i > 0 { -1. } else { 1. };
                let car = |distance| {
                    let mut state = new.service.at(30.);
                    state.distance = distance;
                    new.car(state, i).steer
                };
                let turn = std::f64::consts::TAU * f64::from(lrv4::WHEEL_RADIUS);
                let steer = [0., 0.25, 0.5, 1.].map(|n| car(400. + n * turn));
                assert!(steer.iter().all(|s| s * flip >= 1. && s * flip <= 2.));
                let step = |a: f32, b: f32| ((b - a) * flip).rem_euclid(1.);
                assert!((step(steer[0], steer[1]) - if i > 0 { 0.75 } else { 0.25 }).abs() < 1e-3);
                assert!((step(steer[0], steer[2]) - 0.5).abs() < 1e-3);
                let whole = step(steer[0], steer[3]);
                assert!(whole.min(1. - whole) < 1e-3);
            }
            assert_eq!(old.car(old.service.at(30.), 0).steer, 1.);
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
        for line in train.lines.iter() {
            if line.r.line == "BART" {
                let header =
                    lib.materials[(line.destination & 0xffffff) as usize].params[3] as usize;
                assert_ne!(header, 0);
                let lcd = lib.materials[header];
                assert_eq!(lcd.params[0] as u32, models[0].system_map);
                assert_eq!(lcd.params[1] as usize, line.r.stops.len());
                for (i, stop) in line.r.stops.iter().enumerate() {
                    let call = &line.service.calls[i];
                    let record = lib.materials[header + i + 1];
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

/// (`--interior-light`) How near a light rail car is a room with its lamps (its middle from the eye).
const CARS_LIT_M: f64 = 45.0;

/// The cars' rooms and lamps, each where the car is drawn.
fn publish_cars(cars: &[GpuAgent]) {
    let (mut rooms, mut lamps) = (vec![], vec![]);
    for car in cars {
        let (at, rot) = (DVec3::from(car.pos.map(f64::from)), Quat::from_array(car.rot));
        let world = |p: [f64; 3]| (at + (rot * DVec3::from(p).as_vec3()).as_dvec3()).to_array();
        rooms.extend(eo_render::room_base::rail_car_rooms(world));
        lamps.extend(eo_render::room_base::rail_car_lamps(world));
    }
    eo_render::room_base::set_moving("trains", rooms);
    // (`lights_out`) the saloon lamps are sources
    if eo_render::true_sources::lights_out() {
        lamps.clear();
    }
    eo_render::room_base::set_moving_lamps("trains", lamps);
}
