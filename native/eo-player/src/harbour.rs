//! Harbour boats in the physics world: each a Rapier body floating on the sea
//! the water draws (eo-water `sea`). Powered boats can leave their berths.
//!
//! The sea is the drawn one: the sea state's plan and the world clock give
//! the same surface on every machine, so the server's world for each player
//! and each client's own float the same boats (a boat is a damped body
//! driven by the waves: whenever it was spawned, it settles to the same
//! motion within a few seconds). Where the drawn sea has no waves (the
//! shore holds them back, a calm), a boat lies still.
//!
//! A hull floats on six points of its waterplane (three along the
//! waterline, two across), each pushed up by the water over it:
//! rho g A (d0 + h - y), A its share of the waterplane, d0 the depth at
//! which the six carry the boat's displacement in still water, h the drawn
//! sea's height there, y the point's own. The six give the hull its
//! stiffness in heave, roll and pitch (the waterplane's area and inertia);
//! its mass sits a little below the waterline, so it is stable; water
//! damps its motion. Two mooring lines, at the bow and the stern, pull it
//! back to its berth across the water and leave it free to rise and roll.
//!
//! Boats within `SIM_RADIUS_M` of the streaming centre are bodies (players
//! and cars meet them: the `BOAT` layer); the rest float quasi-statically
//! on the same sea for the renderer ([`float_pose`]).

use crate::world::layer;
use eo_water::sea::{Inverse, Sample, SeaField, SeaGrid, Shore};
use glam::{DQuat, DVec3};
use rapier3d::parry::shape::TriMeshFlags;
use rapier3d::prelude::*;
use std::cell::LazyCell;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

/// Boats within this of the streaming centre are bodies, past the second they are dropped.
pub const SIM_RADIUS_M: f64 = 250.0;
pub const DROP_RADIUS_M: f64 = 300.0;
/// The sea's grids lie this far apart in time; a step reads the two about it.
pub const SEA_STEP_S: f64 = 0.2;
/// Sea water (kg/m3).
pub const WATER_DENSITY: f64 = 1025.0;
/// The waterplane's fill of its length x beam (a yacht's is 0.70 to 0.75). INFERRED.
pub const WATERPLANE_COEFFICIENT: f64 = 0.72;
/// The waterline's length against the length overall. INFERRED (the bodies' provenance: 0.86 to 0.92).
pub const LWL_OVER_LOA: f64 = 0.88;
/// The six points: along the waterline at these shares of its length, across at this
/// share of the beam (a rectangle's waterplane inertia: B / sqrt 12).
const ALONG: [f64; 3] = [-0.33, 0.0, 0.33];
const ACROSS: f64 = 0.289;
/// The centre of mass below the waterline, a share of the depth of the canoe body. INFERRED.
const MASS_BELOW: f64 = 0.4;
/// Water's damping of the hull's motion (1/s): Rapier's linear and angular damping. INFERRED.
const LINEAR_DAMPING: f32 = 0.9;
const ANGULAR_DAMPING: f32 = 1.6;
/// Mooring lines: the period of the hull's surge on them (s) and their damping ratio. INFERRED.
const MOORING_PERIOD_S: f64 = 9.0;
const MOORING_DAMPING: f64 = 0.6;
/// Released hulls resist motion across the keel more strongly than along it.
/// Damping coefficients in inverse seconds, tuned for the playable boats.
const SURGE_DAMPING: f64 = 0.12;
const SWAY_DAMPING: f64 = 2.4;
const REVERSE_THRUST_SCALE: f64 = 0.65;
const RUDDER_ARM_OVER_LOA: f64 = 0.35;
const MAX_RUDDER_YAW_RATE: f64 = 0.58;

/// Propulsion profiles for the harbour's powered hulls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motor {
    Auxiliary,
    Yacht,
    Fishing,
    Jet,
}

impl Motor {
    /// Full-throttle acceleration, forward and reverse terminal speeds (SI).
    /// These are gameplay values for the simplified propulsion model.
    fn limits(self) -> (f64, f64, f64) {
        match self {
            // Displacement cruiser under auxiliary diesel. The reference 34-foot hull has a
            // 9.09 m waterline and 26.1 kW engine (manufacturer brochure, p. 4). The
            // 3.5 m/s target is 6.8 knots, below the estimated 7.3-knot hull speed.
            Self::Auxiliary => (0.72, 3.5, 1.1),
            Self::Yacht => (2.8, 9.0, 2.8),
            Self::Fishing => (1.6, 6.0, 2.2),
            Self::Jet => (4.0, 13.0, 3.0),
        }
    }
}

/// What a hull floats by (eo-props `boats::Body`, from the bodies' provenance).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hull {
    /// Length overall, beam of the hull (m).
    pub loa: f64,
    pub beam: f64,
    /// Displacement (kg).
    pub mass_kg: f64,
}

impl Hull {
    /// Unit direction towards the water at a side gate or stern platform, and the hull extent on that axis.
    pub fn station_outward(self, mark: DVec3) -> (DVec3, f64) {
        if mark.x.abs() > self.beam * 0.2 {
            (DVec3::X * mark.x.signum(), self.beam * 0.5)
        } else {
            (DVec3::Z * mark.z.signum(), self.loa * 0.5)
        }
    }

    fn lwl(&self) -> f64 {
        self.loa * LWL_OVER_LOA
    }
    fn waterplane(&self) -> f64 {
        WATERPLANE_COEFFICIENT * self.lwl() * self.beam
    }
    /// The canoe body's depth in still water: the six points carry the displacement.
    pub fn rest_depth(&self) -> f64 {
        self.mass_kg / (WATER_DENSITY * self.waterplane())
    }
    /// The hull's height over the waterline (for its collider). INFERRED: 10 % of its length and 0.2 m.
    pub fn freeboard(&self) -> f64 {
        0.1 * self.loa + 0.2
    }
    /// The six points (local: +x port, +z bow, on the waterline).
    fn points(&self) -> [DVec3; 6] {
        let (l, b) = (self.lwl(), self.beam);
        let mut p = [DVec3::ZERO; 6];
        for (i, a) in ALONG.iter().enumerate() {
            p[i * 2] = DVec3::new(ACROSS * b, 0.0, a * l);
            p[i * 2 + 1] = DVec3::new(-ACROSS * b, 0.0, a * l);
        }
        p
    }
}

/// A boat in its berth: its hull, the middle of its waterline on the plan
/// (game metres) and its bow's heading (radians from +x toward +z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moored {
    pub hull: Hull,
    pub pos: [f64; 2],
    pub heading: f64,
    pub motor: Option<Motor>,
}

impl Moored {
    /// The body's yaw (local +z, the bow, toward (sin yaw, cos yaw)).
    pub fn yaw(&self) -> f64 {
        std::f64::consts::FRAC_PI_2 - self.heading
    }
}

/// Every moored boat of the map and the still water's level they float on.
#[derive(Clone, Debug, Default)]
pub struct Fleet {
    pub boats: Vec<Moored>,
    pub sea_y: f64,
    /// Shared authored layouts keyed by fleet index.
    pub interiors: HashMap<usize, Arc<BoatInterior>>,
}

/// Decks and obstructions in metres relative to the hull waterline, with +Z at the bow.
#[derive(Debug)]
pub struct BoatInterior {
    shape: SharedShape,
    pub boarding: Vec<DVec3>,
    pub helm: Option<DVec3>,
}

impl BoatInterior {
    /// The outboard lip at a boarding station, including the height of the actual
    /// gunwale above the cockpit floor. Only queried when a climb starts.
    pub fn boarding_edge(&self, hull: Hull, mark: DVec3) -> (DVec3, DVec3) {
        let (outward, span) = hull.station_outward(mark);
        let range = (span - mark.dot(outward)).max(0.0) + 0.65;
        let direction = (-outward).as_vec3();
        let mut hits = [None; 33];
        let mut outermost = 0.0_f64;
        for (row, hit) in hits.iter_mut().enumerate() {
            // Horizontal rays also find thin vertical planking which a downward
            // probe can miss. Stay below the next deck and above the underwater hull.
            let y = mark.y - 0.40 + 0.04 * row as f64;
            let origin = (mark + outward * range).with_y(y).as_vec3();
            let ray = Ray::new(Vector::from_array(origin.to_array()), Vector::from_array(direction.to_array()));
            if let Some(toi) = self.shape.cast_local_ray(&ray, range as f32, false) {
                let distance = range - f64::from(toi);
                outermost = outermost.max(distance);
                *hit = Some((distance, y));
            }
        }
        let top = hits.into_iter().flatten().filter(|(d, _)| *d >= outermost - 0.16)
            .map(|(_, y)| y + 0.02).fold(mark.y, f64::max);
        ((mark + outward * outermost).with_y(top), outward)
    }

    pub fn new(
        triangles: Vec<[[f64; 3]; 3]>,
        boarding: Vec<[f64; 3]>,
        helm: Option<[f64; 3]>,
    ) -> anyhow::Result<Self> {
        let boarding: Vec<_> = boarding.into_iter().map(DVec3::from_array).collect();
        let helm = helm.map(DVec3::from_array);
        anyhow::ensure!(!boarding.is_empty() && boarding.iter().copied().chain(helm).all(DVec3::is_finite), "invalid boat interaction points");
        let mut vertices = Vec::with_capacity(3 * triangles.len());
        let mut indices = Vec::with_capacity(triangles.len());
        for triangle in triangles {
            let triangle = triangle.map(|p| Vector::from_array(p.map(|v| v as f32)));
            anyhow::ensure!(triangle.iter().all(|p| p.is_finite()), "non-finite boat collision triangle");
            let i = u32::try_from(vertices.len())?;
            vertices.extend(triangle);
            indices.push([i, i + 1, i + 2]);
        }
        let flags = TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED | TriMeshFlags::DELETE_DEGENERATE_TRIANGLES;
        let shape = SharedShape::trimesh_with_flags(vertices, indices, flags)?;
        Ok(Self { shape, boarding, helm })
    }
}

/// Where the shore field is read (the water's citywide field, or a test's).
pub trait ShoreLookup: Send + Sync {
    fn shore(&self, x: f64, z: f64) -> Shore;
}

impl ShoreLookup for eo_water::field::ShoreField {
    fn shore(&self, x: f64, z: f64) -> Shore {
        Shore::of(self, x, z)
    }
}

impl ShoreLookup for eo_water::WaterData {
    fn shore(&self, x: f64, z: f64) -> Shore {
        Shore::of(&self.field, x, z)
    }
}

/// The sea the boats float on: one plan's field (eo-water `SeaField`), the
/// shore field, and its grids on a lattice of times (`SEA_STEP_S`), built
/// once each and ahead of need on threads of their own.
pub struct Sea {
    field: Arc<SeaField>,
    shore: Arc<dyn ShoreLookup>,
    grids: Mutex<HashMap<i64, Option<Arc<SeaGrid>>>>,
    ready: Condvar,
}

impl Sea {
    pub fn new(field: Arc<SeaField>, shore: Arc<dyn ShoreLookup>) -> Arc<Self> {
        Arc::new(Self { field, shore, grids: Mutex::new(HashMap::new()), ready: Condvar::new() })
    }

    pub(crate) fn incident(&self, x: f64, z: f64) -> eo_water::transport::Band {
        self.field.dominant(x, z)
    }

    pub fn shore(&self, x: f64, z: f64) -> Shore {
        self.shore.shore(x, z)
    }

    /// The drawn sea at a point and time if its grids are built (else starts them; the
    /// renderer's read, which never waits).
    pub fn try_sample(self: &Arc<Self>, x: f64, z: f64, t: f64) -> Option<Sample> {
        self.try_at(t).map(|s| s.sample(x, z))
    }

    /// The drawn sea at time `t` if its grids are built (else starts them), for any
    /// number of points: the grids looked up once (a frame's boats read it at each of
    /// their six points; `try_sample` per point locked the grids five times).
    pub fn try_at(self: &Arc<Self>, t: f64) -> Option<SeaAt> {
        let k = (t / SEA_STEP_S).floor();
        let f = t / SEA_STEP_S - k;
        let k = k as i64;
        // Most reads share a pair for twelve physics ticks. Lock once on
        // a cache hit, including the prefetch horizon.
        let mut g = self.grids.lock().unwrap();
        if !(0..=3).all(|ahead| g.contains_key(&(k + ahead))) {
            drop(g);
            for ahead in 0..=3 {
                self.prefetch(k + ahead, k);
            }
            g = self.grids.lock().unwrap();
        }
        let (a, b) = (g.get(&k)?.clone()?, g.get(&(k + 1))?.clone()?);
        drop(g);
        Some(SeaAt { sea: self.clone(), a, b, f })
    }

    /// The drawn surface over (x, z) between two grids' times (`f` of the way
    /// from `a` to `b`): the sea blended in time at each point the inverse
    /// reads (eo-water `sea::surface_at`), with the shore's hold and the place's
    /// amplitudes at (x, z).
    /// (`--no-sea-exact-height`: each grid's first-order reading at (x, z), blended, as before.)
    fn surface(&self, a: &SeaGrid, b: &SeaGrid, f: f64, x: f64, z: f64, how: Inverse) -> Sample {
        match how {
            Inverse::FirstOrder => {
                let shore = self.shore(x, z);
                Sample::lerp(a.sample_with(x, z, shore, Inverse::FirstOrder), b.sample_with(x, z, shore, Inverse::FirstOrder), f)
            }
            how => {
                // the place's and the shore's weights at (x, z), read once (as `SeaGrid::sample_with`)
                let w = a.weights(x, z, self.shore(x, z));
                eo_water::sea::surface_at(x, z, how, |qx, qz| Sample::lerp(a.field_at(qx, qz, &w), b.field_at(qx, qz, &w), f))
            }
        }
    }

    /// Start the grid at lattice time `k` on a thread unless it is there or coming.
    fn prefetch(self: &Arc<Self>, k: i64, now: i64) {
        let mut g = self.grids.lock().unwrap();
        if g.contains_key(&k) {
            return;
        }
        // Retire grids and their cached columns on the worker that builds their replacements.
        // Only the map entries move while a render or physics thread holds the lock.
        let mut retired = Vec::new();
        if g.len() >= 9 {
            retired.extend(g.extract_if(|&q, _| q < now - 2 || q > now + 6).filter_map(|(_, grid)| grid));
        }
        g.insert(k, None);
        drop(g);
        let me = self.clone();
        std::thread::Builder::new()
            .name("eo-player-sea".into())
            .spawn(move || {
                drop(retired);
                let grid = Arc::new(me.field.grid(k as f64 * SEA_STEP_S));
                // A camera cut can retire this request before it finishes.
                let previous = {
                    let mut active = me.grids.lock().unwrap();
                    if let Some(slot @ None) = active.get_mut(&k) {
                        *slot = Some(grid.clone());
                        if k > now + 1 { active.get(&now).and_then(Clone::clone) } else { None }
                    } else {
                        None
                    }
                };
                me.ready.notify_all();
                // Only predict columns for a future grid, after publication.
                if let Some(previous) = previous { grid.warm_from(&previous); }
            })
            .expect("spawn sea grid");
    }

    /// The grid at lattice time `k` (waits for it if it is still being built).
    fn grid(self: &Arc<Self>, k: i64) -> Arc<SeaGrid> {
        let mut g = self.grids.lock().unwrap();
        loop {
            match g.get(&k) {
                Some(Some(grid)) => return grid.clone(),
                Some(None) => g = self.ready.wait(g).unwrap(),
                // forgotten by a reader at another time (`try_sample`): asked for again.
                None => {
                    drop(g);
                    self.prefetch(k, k);
                    g = self.grids.lock().unwrap();
                }
            }
        }
    }

    /// The grids held (built or being built), for the memory tests.
    pub fn grids_held(&self) -> usize {
        self.grids.lock().unwrap().len()
    }

    /// Physics waits for both grids, then samples every hull at the same time
    /// without touching the grid mutex again.
    pub(crate) fn at(self: &Arc<Self>, t: f64) -> SeaAt {
        if let Some(ready) = self.try_at(t) { return ready; }
        let k = (t / SEA_STEP_S).floor();
        let f = t / SEA_STEP_S - k;
        let (a, b) = (self.grid(k as i64), self.grid(k as i64 + 1));
        SeaAt { sea: self.clone(), a, b, f }
    }

    /// The drawn sea at a point and world time (between its grids' times).
    pub fn sample(self: &Arc<Self>, x: f64, z: f64, t: f64) -> Sample {
        self.at(t).sample(x, z)
    }
}

/// The drawn sea at one time, between its two grids (`Sea::try_at`).
pub struct SeaAt {
    sea: Arc<Sea>,
    a: Arc<SeaGrid>,
    b: Arc<SeaGrid>,
    f: f64,
}

/// The six first-order heights at each end of the current sea interval.
/// A weak grid reference distinguishes a changed sea at the same time
/// without retaining its retired wave data.
#[derive(Default)]
struct GridHeights {
    grid: std::sync::Weak<SeaGrid>,
    heights: [f64; 6],
}

/// One per mooring. Only the wave readings are fixed between grid changes.
/// The height interpolation, tide and fitted attitude still run every frame.
#[derive(Default)]
pub struct MooringSamples {
    berth: Option<Moored>,
    a: GridHeights,
    b: GridHeights,
}

impl MooringSamples {
    /// Read the same six points as `float_pose_with`. Only the first-order
    /// inverse samples each endpoint independently before interpolation.
    pub fn pose(&mut self, sea: &SeaAt, m: &Moored, sea_y: f64, how: Inverse) -> (DVec3, DQuat) {
        if how != Inverse::FirstOrder {
            return float_pose_with(m, sea_y, |x, z| Some(sea.sample_with(x, z, how).height)).unwrap();
        }
        if self.b.grid.as_ptr() == Arc::as_ptr(&sea.a) {
            std::mem::swap(&mut self.a, &mut self.b);
        }
        let moved = self.berth.as_ref() != Some(m);
        let read_a = moved || self.a.grid.as_ptr() != Arc::as_ptr(&sea.a);
        let read_b = moved || self.b.grid.as_ptr() != Arc::as_ptr(&sea.b);
        let mut points = self.a.heights.iter_mut().zip(&mut self.b.heights);
        let pose = float_pose_with(m, sea_y, |x, z| {
            let (a, b) = points.next().unwrap();
            if read_a || read_b {
                let shore = sea.sea.shore(x, z);
                if read_a { *a = sea.a.sample_with(x, z, shore, how).height; }
                if read_b { *b = sea.b.sample_with(x, z, shore, how).height; }
            }
            Some(*a + (*b - *a) * sea.f)
        }).unwrap();
        if read_a { self.a.grid = Arc::downgrade(&sea.a); }
        if read_b { self.b.grid = Arc::downgrade(&sea.b); }
        if moved { self.berth = Some(*m); }
        pose
    }
}

impl SeaAt {
    fn float_pose(&self, m: &Moored, sea_y: f64) -> (DVec3, DQuat) {
        float_pose_with(m, sea_y, |x, z| Some(self.sample(x, z).height)).expect("a waiting read")
    }

    /// Difference the two bracketing grids at the same material point.
    /// Driving over a crest must not add the hull's speed to the current.
    pub(crate) fn motion(&self, x: f64, z: f64) -> (f64, DVec3) {
        let s = self.sample(x, z);
        let w = self.a.weights(x, z, self.sea.shore(x, z));
        let position = |grid: &SeaGrid| {
            let q = grid.field_at(x - s.shift[0], z - s.shift[1], &w);
            DVec3::new(q.shift[0], q.height, q.shift[1])
        };
        (s.height, (position(&self.b) - position(&self.a)) / SEA_STEP_S)
    }

    /// Surface and material velocity at the same inverse-displaced point.
    /// Each cascade attenuates with its own energy-weighted wave number.
    pub(crate) fn particles(&self, at: DVec3, depth: f64, still: f64, tide: f64,
        local: &eo_water::near_water::Local, flags: u8) -> (Sample, DVec3, DVec3) {
        use eo_water::transport::{self, ACTION, DEPTH, DRIFT};
        let (x, z) = (at.x, at.z);
        let mut weights = self.a.weights(x, z, self.sea.shore(x, z));
        let jet = if flags & ACTION != 0 { eo_water::current::jet(x, z) } else { 0. };
        if jet > 0. {
            for (w, gain) in weights.iter_mut().zip(transport::wave_action(tide, self.sea.field.wind_direction)) {
                *w *= 1. + jet * (gain - 1.);
            }
        }
        let (dx, dz) = (local.phase[0], local.phase[1]);
        for w in &mut weights { *w *= 1. + local.gain_delta; }
        let s = eo_water::sea::surface_at(x, z, eo_water::sea::inverse(), |a, b| {
            let read = |grid: &SeaGrid| grid.field_at(a + dx, b + dz, &weights);
            Sample::lerp(read(&self.a), read(&self.b), self.f)
        });
        let d = (still + s.height + local.height - at.y).max(0.);
        let mut orbital = DVec3::ZERO;
        let mut drift = DVec3::ZERO;
        for (i, w) in weights.into_iter().enumerate() {
            if w == 0. { continue; }
            let band = self.sea.field.bands[i];
            let read = |grid: &SeaGrid| {
                let a = grid.read(i, x - s.shift[0] + dx, z - s.shift[1] + dz);
                DVec3::new(a[3], a[0], a[4])
            };
            let [h, v] = if flags & DEPTH != 0 {
                transport::orbital(band.k, depth, d)
            } else { [(-0.5*d).exp(); 2] };
            orbital += (read(&self.b) - read(&self.a)) * DVec3::new(h, v, h) * (w / SEA_STEP_S);
            if flags & DRIFT != 0 {
                let [u, v] = band.stokes(w, d);
                drift += DVec3::new(u, 0., v);
            }
        }
        (s, orbital, drift)
    }

    /// The drawn sea over a point (`Sea::try_sample`'s).
    pub fn sample(&self, x: f64, z: f64) -> Sample {
        self.sample_with(x, z, eo_water::sea::inverse())
    }

    /// The drawn sea over a point by the given reading (the renderer reads the boats
    /// far from the camera to first order: eo-app `boats::EXACT_RADIUS_M`).
    pub fn sample_with(&self, x: f64, z: f64, how: Inverse) -> Sample {
        self.sea.surface(&self.a, &self.b, self.f, x, z, how)
    }
}

/// A boat's pose floating at rest on the sea at `t`, without dynamics: its
/// six points' water levels fitted by a plane (the heave, the roll and the
/// pitch the waterplane's stiffness alone would give). The renderer's pose
/// for a boat no body carries.
pub fn float_pose(sea: &Arc<Sea>, m: &Moored, sea_y: f64, t: f64) -> (DVec3, DQuat) {
    sea.at(t).float_pose(m, sea_y)
}

/// `float_pose` from whatever reads the sea's height (None: not yet built).
pub fn float_pose_with(m: &Moored, sea_y: f64, mut height: impl FnMut(f64, f64) -> Option<f64>) -> Option<(DVec3, DQuat)> {
    let yaw = DQuat::from_rotation_y(m.yaw());
    let centre = DVec3::new(m.pos[0], sea_y, m.pos[1]);
    let pts = m.hull.points();
    let (mut h, mut roll_num, mut roll_den, mut pitch_num, mut pitch_den) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let w = centre + yaw * p;
        let s = height(w.x, w.z)?;
        h += s / 6.0;
        roll_num += s * p.x;
        roll_den += p.x * p.x;
        pitch_num += s * p.z;
        pitch_den += p.z * p.z;
    }
    // the waterplane takes the water's slope: a rotation r about +z lifts a point x to port by
    // x sin r, a rotation p about +x drops a point z forward by z sin p.
    let (roll, pitch) = ((roll_num / roll_den).atan(), -(pitch_num / pitch_den).atan());
    let rot = yaw * DQuat::from_rotation_x(pitch) * DQuat::from_rotation_z(roll);
    Some((centre + DVec3::Y * h, rot))
}

#[derive(Clone, Copy, Default)]
struct BoatInput {
    thrust: f64,
    steer: f64,
}

/// A streamed powered boat's pose and velocity at the fixed step.
#[derive(Clone, Copy, Debug)]
pub struct BoatPose {
    pub body: RigidBodyHandle,
    pub position: DVec3,
    pub rotation: DQuat,
    pub hull: Hull,
    pub motor: Motor,
    pub velocity: DVec3,
}

impl BoatPose {
    pub fn forward_speed(self) -> f64 {
        self.velocity.dot(self.rotation * DVec3::Z)
    }
}

/// The fixed-step transform of any streamed boat, including sailing boats.
#[derive(Clone, Copy, Debug)]
pub struct DeckPose {
    pub body: RigidBodyHandle,
    pub position: DVec3,
    pub rotation: DQuat,
    pub hull: Hull,
    pub motor: Option<Motor>,
    pub velocity: DVec3,
}

impl DeckPose {
    pub fn point(self, local: DVec3) -> DVec3 {
        self.position + self.rotation * local
    }

}

struct BoatBody {
    body: RigidBodyHandle,
    collider: ColliderHandle,
    unmoored: bool,
    helm: Option<BoatInput>,
}

fn position_and_rotation(body: &RigidBody) -> (DVec3, DQuat) {
    let (p, q) = (body.translation(), body.rotation());
    (DVec3::new(p.x as f64, p.y as f64, p.z as f64), DQuat::from_xyzw(q.x as f64, q.y as f64, q.z as f64, q.w as f64))
}

fn collision_groups(unmoored: bool, interior: bool) -> InteractionGroups {
    let mut filter = layer::VEHICLE | layer::BOAT | layer::BOAT_HULL;
    let group = if interior {
        layer::BOAT_HULL
    } else {
        filter |= layer::CHARACTER;
        layer::BOAT
    };
    if unmoored {
        filter |= layer::WORLD | layer::STREET;
    }
    InteractionGroups::new(group, filter, InteractionTestMode::And)
}

/// The boats a physics world carries now.
pub struct Harbour {
    pub fleet: Arc<Fleet>,
    pub sea: Arc<Sea>,
    bodies: HashMap<usize, BoatBody>,
    /// Released boats outside the physics radius keep their last pose and ID.
    dormant: HashMap<usize, (DVec3, DQuat)>,
    /// The sea's clock (s): the world clock the water is drawn at, advanced a fixed step each step.
    pub time: f64,
}

impl Harbour {
    pub fn new(fleet: Arc<Fleet>, sea: Arc<Sea>, time: f64) -> Self {
        Self { fleet, sea, bodies: HashMap::new(), dormant: HashMap::new(), time }
    }

    pub fn boat(&self, physics: &PhysicsWorld, index: usize) -> Option<BoatPose> {
        let DeckPose { body, position, rotation, hull, motor, velocity } = self.deck_boat(physics, index)?;
        Some(BoatPose { body, position, rotation, hull, motor: motor?, velocity })
    }

    pub fn deck_boat(&self, physics: &PhysicsWorld, index: usize) -> Option<DeckPose> {
        let m = self.fleet.boats.get(index)?;
        let body = self.bodies.get(&index)?.body;
        let rb = physics.bodies.get(body)?;
        let (position, rotation) = position_and_rotation(rb);
        let v = rb.linvel();
        let velocity = DVec3::new(v.x as f64, v.y as f64, v.z as f64);
        Some(DeckPose { body, position, rotation, hull: m.hull, motor: m.motor, velocity })
    }

    pub fn interior(&self, index: usize) -> Option<&BoatInterior> {
        self.fleet.interiors.get(&index).map(Arc::as_ref)
    }

    pub(crate) fn interior_index(&self, body: RigidBodyHandle) -> Option<usize> {
        self.bodies.iter().find_map(|(&index, boat)| {
            (body == boat.body && self.interior(index).is_some()).then_some(index)
        })
    }

    pub(crate) fn has_decks(&self) -> bool {
        !self.bodies.is_empty() && !self.fleet.interiors.is_empty()
    }

    pub fn boardable_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.bodies.iter().filter_map(|(&index, b)| {
            (b.helm.is_none() && (self.fleet.boats[index].motor.is_some() || self.interior(index).is_some())).then_some(index)
        })
    }

    /// Take the powered boat's helm and cast off from its berth.
    pub fn claim(&mut self, physics: &mut PhysicsWorld, index: usize) -> bool {
        let Some(b) = self.bodies.get_mut(&index) else { return false };
        if b.helm.is_some() || self.fleet.boats[index].motor.is_none() {
            return false;
        }
        let Some(body) = physics.bodies.get_mut(b.body) else { return false };
        let Some(collider) = physics.colliders.get_mut(b.collider) else { return false };
        body.set_linear_damping(0.0);
        body.enable_ccd(true);
        body.wake_up(true);
        collider.set_collision_groups(collision_groups(true, self.fleet.interiors.contains_key(&index)));
        b.unmoored = true;
        b.helm = Some(BoatInput::default());
        true
    }

    /// Leave the engine in neutral and the boat at sea.
    pub fn release(&mut self, index: usize) {
        if let Some(b) = self.bodies.get_mut(&index) {
            b.helm = None;
        }
    }

    /// Signed thrust and steering, with positive steering towards port.
    pub fn control(&mut self, index: usize, thrust: f64, steer: f64) {
        if let Some(helm) = self.bodies.get_mut(&index).and_then(|b| b.helm.as_mut()) {
            let axis = |v: f64| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
            *helm = BoatInput { thrust: axis(thrust), steer: axis(steer) };
        }
    }

    pub fn is_unmoored(&self, index: usize) -> bool {
        self.dormant.contains_key(&index) || self.bodies.get(&index).is_some_and(|b| b.unmoored)
    }

    /// Bodies for the boats near `center`, none for those far from it (canonical order: by index).
    pub fn stream(&mut self, physics: &mut PhysicsWorld, center: DVec3) {
        let near = |[x, z]: [f64; 2], r: f64| (x - center.x).hypot(z - center.z) <= r;
        let mut gone: Vec<_> = self.bodies.iter().filter_map(|(&i, b)| {
            if b.helm.is_some() {
                return None;
            }
            let at = if b.unmoored {
                let p = physics.bodies.get(b.body)?.translation();
                [f64::from(p.x), f64::from(p.z)]
            } else {
                self.fleet.boats[i].pos
            };
            (!near(at, DROP_RADIUS_M)).then_some(i)
        }).collect();
        gone.sort_unstable();
        for i in gone {
            if let Some(b) = self.bodies.remove(&i) {
                if b.unmoored && let Some(body) = physics.bodies.get(b.body) {
                    self.dormant.insert(i, position_and_rotation(body));
                }
                physics.remove_body_with_colliders(b.body, true);
            }
        }
        // Fetch the sea only if a newly streamed boat needs a floating pose.
        let sea = LazyCell::new(|| self.sea.at(self.time));
        for i in 0..self.fleet.boats.len() {
            let m = self.fleet.boats[i];
            let at = self.dormant.get(&i).map_or(m.pos, |(p, _)| [p.x, p.z]);
            if self.bodies.contains_key(&i) || !near(at, SIM_RADIUS_M) {
                continue;
            }
            let saved = self.dormant.remove(&i);
            let unmoored = saved.is_some();
            let (pos, rot) = saved.unwrap_or_else(|| sea.float_pose(&m, self.fleet.sea_y + eo_water::tide::offset_m()));
            let hull = m.hull;
            let depth = 2.0 * hull.rest_depth();
            let (fb, half_b, half_l) = (hull.freeboard(), hull.beam / 2.0, hull.loa / 2.0);
            let pose = Pose::from_parts(Vector::new(pos.x as f32, pos.y as f32, pos.z as f32), Rotation::from_xyzw(rot.x as f32, rot.y as f32, rot.z as f32, rot.w as f32));
            let (b, l) = (hull.beam, hull.loa);
            let body = RigidBodyBuilder::dynamic()
                .pose(pose)
                .linear_damping(if unmoored { 0.0 } else { LINEAR_DAMPING })
                .angular_damping(ANGULAR_DAMPING)
                .ccd_enabled(unmoored)
                .additional_mass_properties(MassProperties::new(
                    Vector::new(0.0, (-MASS_BELOW * depth) as f32, 0.0),
                    hull.mass_kg as f32,
                    // roll about z (k = 0.35 B), pitch about x and yaw (k = 0.25 L)
                    Vector::new((hull.mass_kg * (0.25 * l).powi(2)) as f32, (hull.mass_kg * (0.25 * l).powi(2)) as f32, (hull.mass_kg * (0.35 * b).powi(2)) as f32),
                ))
                .build();
            let body = physics.insert_body(body);
            let interior = self.interior(i);
            let collider = ColliderBuilder::cuboid(half_b as f32, ((fb + depth) / 2.0) as f32, half_l as f32)
                .translation(Vector::new(0.0, ((fb - depth) / 2.0) as f32, 0.0))
                .density(0.0)
                .friction(0.6)
                .restitution(0.05)
                .collision_groups(collision_groups(unmoored, interior.is_some()))
                .build();
            let collider = physics.insert_collider(collider, Some(body));
            if let Some(interior) = interior {
                let walking = ColliderBuilder::new(interior.shape.clone())
                    .density(0.0)
                    .collision_groups(InteractionGroups::new(layer::BOAT, layer::CHARACTER, InteractionTestMode::And))
                    .build();
                physics.insert_collider(walking, Some(body));
            }
            let (bodies, colliders) = (&mut physics.bodies, &physics.colliders);
            bodies[body].recompute_mass_properties_from_colliders(colliders);
            self.bodies.insert(i, BoatBody { body, collider, unmoored, helm: None });
        }
    }

    /// Before a physics step: each body's buoyancy at its six points, its
    /// mooring lines or helm; then the sea's clock moves on by the step.
    pub fn apply_forces(&mut self, physics: &mut PhysicsWorld, dt: f64) {
        self.apply_in_water(physics, dt, None, None);
    }

    pub(crate) fn apply_in_water(
        &mut self,
        physics: &mut PhysicsWorld,
        dt: f64,
        motion: Option<&crate::water::WaterMotion>,
        ground: Option<&dyn crate::world::GroundProvider>,
    ) {
        let t = self.time;
        let sea = LazyCell::new(|| self.sea.at(t));
        let sea_y = self.fleet.sea_y + eo_water::tide::offset_m();
        let weight_per_m3 = WATER_DENSITY * f64::from(-physics.gravity.y);
        let mut keys: Vec<usize> = self.bodies.keys().copied().collect();
        keys.sort_unstable(); // a fixed order on every machine
        for i in keys {
            let m = self.fleet.boats[i];
            let b = &self.bodies[&i];
            let Some(rb) = physics.bodies.get_mut(b.body) else { continue };
            rb.reset_forces(false);
            rb.reset_torques(false);
            let (pos, rot) = position_and_rotation(rb);
            let hull = m.hull;
            let (d0, area, top) = (hull.rest_depth(), hull.waterplane() / 6.0, hull.rest_depth() + hull.freeboard());
            let mut immersion = 0.0;
            let mut weighted_flow = DVec3::ZERO;
            // One depth lookup per hull, six displacement and flow samples.
            let bed = motion.and_then(|_| ground?.water_column(pos.x, pos.z)).map(|c| c.0);
            for pt in hull.points() {
                let w = pos + rot * pt;
                let flow = match (motion, bed) {
                    (Some(env), Some(floor)) => env.sample(Some(&sea), t, w, floor, sea_y),
                    _ => crate::water::Flow { height: sea.sample(w.x, w.z).height, ..Default::default() },
                };
                let depth = (d0 + sea_y + flow.height - w.y).clamp(0.0, top);
                immersion += depth;
                weighted_flow += flow.velocity * depth;
                let f = weight_per_m3 * area * depth;
                rb.add_force_at_point(Vector::new(0.0, f as f32, 0.0), Vector::new(w.x as f32, w.y as f32, w.z as f32), true);
            }
            let wet = (immersion / (6.0 * d0)).clamp(0.0, 1.0);
            let water_velocity = weighted_flow / immersion.max(1e-6);
            if b.unmoored && let Some(motor) = m.motor {
                apply_propulsion(rb, hull, rot, motor, b.helm.unwrap_or_default(), wet, water_velocity);
                continue;
            }
            if wet > 0.0 && water_velocity != DVec3::ZERO {
                // Rapier damps a moored boat relative to land. Add back the
                // velocity of the water, leaving the lines fixed to the dock.
                let force = water_velocity * (f64::from(LINEAR_DAMPING) * hull.mass_kg * wet);
                rb.add_force(Vector::from_array(force.as_vec3().to_array()), true);
            }
            // the mooring lines: the bow and the stern pulled back across the water to their berth.
            let rest_rot = DQuat::from_rotation_y(m.yaw());
            let rest = DVec3::new(m.pos[0], sea_y, m.pos[1]);
            let k = hull.mass_kg / 2.0 * (std::f64::consts::TAU / MOORING_PERIOD_S).powi(2);
            let c = 2.0 * MOORING_DAMPING * (k * hull.mass_kg / 2.0).sqrt();
            for end in [0.45, -0.45] {
                let local = DVec3::new(0.0, 0.0, end * hull.loa);
                let (now, want) = (pos + rot * local, rest + rest_rot * local);
                // The hull rotates about its submerged mass centre, so even
                // pure roll moves the line attachments across the water.
                let point = Vector::new(now.x as f32, now.y as f32, now.z as f32);
                let vel = rb.velocity_at_point(point);
                let f = (want - now) * k - DVec3::from_array(vel.to_array().map(f64::from)) * c;
                rb.add_force_at_point(Vector::new(f.x as f32, 0.0, f.z as f32), point, true);
            }
        }
        self.time += dt;
    }

    /// Only mobile hulls generate displacement wakes. Reuse the stable fleet
    /// indices to keep source summation independent of hash iteration order.
    pub(crate) fn wake_sources(&self, physics: &PhysicsWorld, mut emit: impl FnMut(DVec3, DVec3, f64)) {
        let mut moving: Vec<_> = self.bodies.iter().filter(|(_, b)| b.unmoored).collect();
        moving.sort_unstable_by_key(|&(&i, _)| i);
        for (&i, b) in moving {
            if let Some(rb) = physics.bodies.get(b.body) {
                let hull = self.fleet.boats[i].hull;
                let v = DVec3::from_array(rb.linvel().to_array().map(f64::from));
                emit(position_and_rotation(rb).0, v, hull.beam * hull.rest_depth());
            }
        }
    }

    /// The boats the bodies carry now: (fleet index, waterline middle, rotation).
    pub fn poses(&self, physics: &PhysicsWorld) -> Vec<(usize, DVec3, DQuat)> {
        let mut out: Vec<(usize, DVec3, DQuat)> = self
            .bodies
            .iter()
            .filter_map(|(&i, b)| {
                let rb = physics.bodies.get(b.body)?;
                let (p, q) = position_and_rotation(rb);
                Some((i, p, q))
            })
            .collect();
        out.extend(self.dormant.iter().map(|(&i, &(p, q))| (i, p, q)));
        out.sort_unstable_by_key(|p| p.0);
        out
    }

    pub fn bodies(&self) -> usize {
        self.bodies.len()
    }
}

fn apply_propulsion(rb: &mut RigidBody, hull: Hull, rot: DQuat, motor: Motor, helm: BoatInput, wet: f64, water_velocity: DVec3) {
    let nose = rot * DVec3::Z;
    let forward = DVec3::new(nose.x, 0.0, nose.z).normalize_or_zero();
    let port = DVec3::Y.cross(forward);
    let v = rb.linvel();
    let vel = DVec3::new(v.x as f64, v.y as f64, v.z as f64) - water_velocity;
    let surge = vel.dot(forward);
    let (accel, top_speed, reverse_speed) = motor.limits();
    let reverse_accel = accel * REVERSE_THRUST_SCALE;
    let (rated_accel, speed_limit) = if surge < 0.0 { (reverse_accel, reverse_speed) } else { (accel, top_speed) };
    let thrust = helm.thrust * if helm.thrust < 0.0 { reverse_accel } else { accel };
    // Quadratic drag meets full thrust at the chosen speed. The linear term
    // still damps slowly drifting hulls with the helm in neutral.
    let drag = SURGE_DAMPING + surge.abs() * (rated_accel - SURGE_DAMPING * speed_limit) / speed_limit.powi(2);
    let force = (forward * (thrust - drag.min(8.0) * surge)
        - port * (SWAY_DAMPING * vel.dot(port))
        - DVec3::Y * (f64::from(LINEAR_DAMPING) * vel.y)) * (hull.mass_kg * wet);
    rb.add_force(Vector::new(force.x as f32, force.y as f32, force.z as f32), true);

    // Flow along the keel gives the stern authority, with some steerage from
    // propeller wash at docking speed. Steering reverses with the flow.
    let flow = surge + 2.0 * helm.thrust;
    let turn_rate = (0.20 * flow).clamp(-MAX_RUDDER_YAW_RATE, MAX_RUDDER_YAW_RATE);
    let arm = RUDDER_ARM_OVER_LOA * hull.loa;
    let yaw_inertia = hull.mass_kg * (0.25 * hull.loa).powi(2);
    let stern_force = -port * (helm.steer * turn_rate * f64::from(ANGULAR_DAMPING) * yaw_inertia * wet / arm);
    let stern = rb.center_of_mass() - Vector::new(forward.x as f32, 0.0, forward.z as f32) * arm as f32;
    rb.add_force_at_point(Vector::new(stern_force.x as f32, 0.0, stern_force.z as f32), stern, true);
}
