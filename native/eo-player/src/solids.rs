//! The solids the world draws besides the ground, the street surface and the
//! building prisms: the landmarks' own meshes (quay walls, pier and gate sheds,
//! parapets, railings, shore armour, the tram bed), the kit's parts that stand
//! out of a building's footprint (stoops, jambs, sills, gate rails), the street
//! props (poles, trunks, hydrants, benches, bins, meters, shelters) and the
//! parked cars. Each comes from a [`SolidSource`] the collision world asks per
//! tile when it cooks one (`world::cook_tile`), so what is drawn is what a body
//! and a car meet, streamed with the tile and freed with it.
//!
//! Three kinds of solid:
//! * triangles: a drawn mesh as it is drawn (a landmark's), one WORLD trimesh
//!   per tile (its vertical faces flagged `VERTICAL_FACE`, as the kerb faces
//!   are, so a suspension ray grazing one reaches the road behind it);
//! * boxes: oriented cuboids (a prop's profile, a kit part's bounds, a parked
//!   car's body), one compound collider per tile. A box that carries weight
//!   (`SolidBox::support`: a stoop tread) is WORLD, so a body stands on it and
//!   climbs it as it climbs a kerb; the rest are WORLD | `VERTICAL_FACE`:
//!   they stop a body and a car's chassis but no wheel ray rests on them;
//! * prism spans: a building's prism from the kit's drawn floor to its drawn
//!   top instead of the ground's lowest and highest samples.
//!
//! A source whose inputs arrive late (the props, built with the renderer's
//! library after the world) says so (`SolidSource::ready`); a tile cooked
//! before then is marked incomplete and cooked again, and swapped in whole,
//! once they have arrived (`CollisionWorld::pump`), except in a lockstep world,
//! whose tiles must not depend on when a thread finished
//! (`BuildingSet::late_solids`).
//!
//! Kill switches (each restores the previous collision exactly):
//! `--no-landmark-colliders` (no landmark meshes), `--no-claimed-prism-swap`
//! (a record a landmark draws keeps its prism), `--no-kit-prisms` (prisms from
//! the ground samples), `--no-kit-part-colliders` (no kit parts outside the
//! footprint), `--no-prop-colliders` (no props or parked cars).

use std::sync::OnceLock;

use rapier3d::prelude::*;

use crate::world::{TILE_SIZE_M, TileKey, layer, point_in_ring};

/// The switches this module reads from the command line (eo-app accepts them).
pub const SWITCHES: &[&str] = &[
    "--no-landmark-colliders",
    "--no-claimed-prism-swap",
    "--no-kit-prisms",
    "--no-kit-part-colliders",
    "--no-prop-colliders",
];

/// The collision sources requested at launch, before the world supplies meshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolidOptions {
    pub landmarks: bool,
    pub swap: bool,
    pub prisms: bool,
    pub parts: bool,
    pub props: bool,
}

impl SolidOptions {
    pub fn from_args(args: &[String]) -> Self {
        let enabled = |flag: &str| !args.iter().any(|arg| arg == flag);
        let landmarks = enabled("--no-landmark-colliders");
        Self {
            landmarks,
            swap: landmarks && enabled("--no-claimed-prism-swap"),
            prisms: enabled("--no-kit-prisms"),
            parts: enabled("--no-kit-part-colliders"),
            props: enabled("--no-prop-colliders"),
        }
    }
}

fn options() -> &'static SolidOptions {
    static OPTIONS: OnceLock<SolidOptions> = OnceLock::new();
    OPTIONS.get_or_init(|| SolidOptions::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// (`--no-landmark-colliders` off) the landmarks' drawn meshes collide.
pub fn landmark_colliders() -> bool {
    options().landmarks
}

/// (`--no-claimed-prism-swap` off) a record a landmark draws loses its prism
/// where the landmark's own meshes collide over its footprint.
pub fn claimed_prism_swap() -> bool {
    options().swap
}

/// (`--no-kit-prisms` off) a kit building's prism spans its drawn floor to its drawn top.
pub fn kit_prisms() -> bool {
    options().prisms
}

/// (`--no-kit-part-colliders` off) the kit's parts outside a footprint collide.
pub fn kit_part_colliders() -> bool {
    options().parts
}

/// (`--no-prop-colliders` off) the street props and the parked cars collide.
pub fn prop_colliders() -> bool {
    options().props
}

/// One oriented cuboid, world metres: its centre, half extents along its own
/// axes (x across, y up, z along), turned by `yaw` about +Y the three.js way
/// (local +Z faces (sin yaw, 0, cos yaw)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidBox {
    pub center: [f64; 3],
    pub half: [f64; 3],
    pub yaw: f64,
    /// Carries weight (a stoop tread): wheel rays may rest on it.
    pub support: bool,
}

/// What the sources add to one tile.
#[derive(Clone, Debug, Default)]
pub struct TileSolids {
    /// Drawn triangles (world metres), one WORLD trimesh.
    pub triangles: Vec<[[f64; 3]; 3]>,
    /// Oriented boxes, one compound per source a tile (`box_source`).
    pub boxes: Vec<SolidBox>,
    /// The source of each box (its index in `BuildingSet::solids`), filled by
    /// `BuildingSet::solids_in`: the box's collider names it (`solid_user_data`).
    pub box_source: Vec<u8>,
    /// (`--breakaway-props`) The props among the boxes that can give way.
    pub breakables: Vec<crate::breakaway::Breakable>,
    /// Prism spans by building index (`BuildingSet::buildings`): (drawn floor, drawn top).
    pub spans: Vec<(u32, f64, f64)>,
    /// A late input was not ready: the tile is cooked again once it is.
    pub incomplete: bool,
    /// The time each source took (ms), in `BuildingSet::solids` order.
    pub source_ms: Vec<f64>,
}

impl TileSolids {
    /// Add an object by its name in the breakaway table (`data/breakaway.json`): `standing`, the
    /// boxes a body meets while it stands, and `whole`, all of it in its own frame (origin at
    /// `pos`, yaw 0). A name the table does not have, or that holds, is its standing boxes alone.
    /// `index` is the source's own number for it in this tile, handed back when it is loose.
    pub fn add_object(&mut self, name: &str, index: u32, pos: [f64; 3], yaw: f64, standing: impl IntoIterator<Item = SolidBox>, whole: impl FnOnce() -> Vec<SolidBox>) {
        let first = self.boxes.len() as u32;
        self.boxes.extend(standing);
        let boxes = first..self.boxes.len() as u32;
        if let Some(kind) = crate::breakaway::table().breakable(name).filter(|_| !boxes.is_empty()) {
            self.breakables.push(crate::breakaway::Breakable { kind, index, pos, yaw, boxes, whole: whole() });
        }
    }

    pub fn append(&mut self, mut other: TileSolids) {
        self.triangles.append(&mut other.triangles);
        let first = self.boxes.len() as u32;
        self.breakables.extend(other.breakables.drain(..).map(|mut b| {
            b.boxes = b.boxes.start + first..b.boxes.end + first;
            b
        }));
        self.boxes.append(&mut other.boxes);
        self.box_source.append(&mut other.box_source);
        self.spans.append(&mut other.spans);
        self.incomplete |= other.incomplete;
        self.source_ms.append(&mut other.source_ms);
    }
}

/// A source of solids per tile (`world::cook_tile` asks every source of a
/// `BuildingSet` for each tile it cooks, on the cooker threads).
pub trait SolidSource: Send + Sync {
    /// The solids standing in tile `key`; `buildings` are the records the tile
    /// builds prisms for (`BuildingSet::by_tile`).
    fn tile(&self, key: TileKey, buildings: &[u32]) -> TileSolids;
    /// Its inputs have arrived (a late source: the props).
    fn ready(&self) -> bool {
        true
    }
    /// Its inputs for tile `key` have arrived (a source fed tile by tile: the
    /// props, as their workers cook them). An incomplete tile cooks again once
    /// every late source is ready for it.
    fn ready_for(&self, _key: TileKey) -> bool {
        self.ready()
    }
    /// Its inputs arrive after the world is made (`LateSolids`): a lockstep
    /// world leaves it out (`BuildingSet::late_gate`).
    fn late(&self) -> bool {
        false
    }
    /// What it is, for a report (`CollisionWorld::solid_source_name`).
    fn name(&self) -> &'static str {
        "solids"
    }
}

/// The rectangle of tile `key`, [min x, min z], [max x, max z].
pub fn tile_rect(key: TileKey) -> ([f64; 2], [f64; 2]) {
    let (x0, z0) = key.origin();
    ([x0, z0], [x0 + TILE_SIZE_M, z0 + TILE_SIZE_M])
}

/// One drawn mesh kept for collision: positions (x, y, z f32 triples) and
/// triangle indices, with its bounds.
struct SolidMesh {
    positions: Vec<f32>,
    indices: Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
}

/// Drawn meshes (a landmark set's) as a tile source: each tile gets every
/// triangle whose plan bounds touch it (a triangle across a tile seam is in
/// both tiles, as the outcrops' pieces are). Only the mesh data is kept; a
/// tile's triangles are gathered when it is cooked, so nothing is binned at
/// the load.
#[derive(Default)]
pub struct MeshSolids {
    meshes: Vec<SolidMesh>,
}

impl MeshSolids {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a mesh (flat f32 positions, triangle indices into them). Triangles
    /// with an index past the positions are left out.
    pub fn push(&mut self, positions: &[f32], indices: &[u32]) {
        let n = positions.len() / 3;
        let indices: Vec<u32> = indices.chunks_exact(3).filter(|t| t.iter().all(|&i| (i as usize) < n)).flatten().copied().collect();
        if indices.is_empty() {
            return;
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in positions.chunks_exact(3) {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        self.meshes.push(SolidMesh { positions: positions.to_vec(), indices, min, max });
    }

    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(|m| m.indices.len() / 3).sum()
    }

    /// The memory the kept meshes take, bytes.
    pub fn bytes(&self) -> usize {
        self.meshes.iter().map(|m| 4 * (m.positions.len() + m.indices.len())).sum()
    }

    fn triangles(&self, min: [f64; 2], max: [f64; 2], mut each: impl FnMut([[f64; 3]; 3])) {
        for m in &self.meshes {
            if (m.max[0] as f64) < min[0] || (m.min[0] as f64) > max[0] || (m.max[2] as f64) < min[1] || (m.min[2] as f64) > max[1] {
                continue;
            }
            let p = |i: u32| {
                let k = 3 * i as usize;
                [m.positions[k] as f64, m.positions[k + 1] as f64, m.positions[k + 2] as f64]
            };
            for t in m.indices.chunks_exact(3) {
                let tri = [p(t[0]), p(t[1]), p(t[2])];
                let lo_x = tri[0][0].min(tri[1][0]).min(tri[2][0]);
                let hi_x = tri[0][0].max(tri[1][0]).max(tri[2][0]);
                let lo_z = tri[0][2].min(tri[1][2]).min(tri[2][2]);
                let hi_z = tri[0][2].max(tri[1][2]).max(tri[2][2]);
                if hi_x < min[0] || lo_x > max[0] || hi_z < min[1] || lo_z > max[1] {
                    continue;
                }
                each(tri);
            }
        }
    }

    /// The triangles whose plan bounds touch the rectangle [min, max] (x, z).
    pub fn triangles_in(&self, min: [f64; 2], max: [f64; 2]) -> Vec<[[f64; 3]; 3]> {
        let mut out = vec![];
        self.triangles(min, max, |t| out.push(t));
        out
    }

    /// How much of a footprint the meshes stand over: of the triangles whose
    /// centroid lies inside `ring` or within `margin` of it, the area of those
    /// that are walls (their normal within `WALL_NORMAL_Y` of level), and their
    /// height span.
    pub fn walls_in_ring(&self, ring: &[[f64; 2]], margin: f64) -> (f64, f64, f64) {
        let (mut min, mut max) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in ring {
            min = [min[0].min(p[0] - margin), min[1].min(p[1] - margin)];
            max = [max[0].max(p[0] + margin), max[1].max(p[1] + margin)];
        }
        let (mut area, mut lo, mut hi) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
        self.triangles(min, max, |t| {
            let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0];
            if !point_in_ring(c[0], c[1], ring) && crate::world::distance_to_ring(c[0], c[1], ring) > margin {
                return;
            }
            let a = sub(t[1], t[0]);
            let b = sub(t[2], t[0]);
            let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len <= 0.0 || (n[1] / len).abs() > WALL_NORMAL_Y {
                return;
            }
            area += 0.5 * len;
            for p in t {
                lo = lo.min(p[1]);
                hi = hi.max(p[1]);
            }
        });
        (area, lo, hi)
    }
}

/// A face whose unit normal's vertical part is under this is a wall (within
/// about 17 degrees of vertical): the faces that stop a body walking into a
/// footprint, as against the floors and roofs over it.
pub const WALL_NORMAL_Y: f64 = 0.3;

/// A record a landmark draws keeps its prism unless the landmark's walls
/// stand over this share of the prism's own wall area (its ring's perimeter
/// times its height): a landmark that draws the building's walls gives them
/// their collision; one that draws a sign or a spire leaves the prism.
pub const CLAIM_WALL_COVER: f64 = 0.5;
/// Landmark walls within this distance outside a record's ring count as its
/// walls (a facade drawn on the ring line, its centroid on either side).
pub const CLAIM_WALL_MARGIN_M: f64 = 1.0;

impl MeshSolids {
    /// (`--no-claimed-prism-swap` off) The meshes draw the walls of a record
    /// (its `ring`, `height` m tall) a landmark claims: their wall area over
    /// its footprint is at least `CLAIM_WALL_COVER` of the prism's, so the
    /// prism gives way to them (eo-app solids.rs, the collision census).
    pub fn covers_record(&self, ring: &[[f64; 2]], height: f64) -> bool {
        if ring.len() < 3 {
            return false;
        }
        let perimeter: f64 = (0..ring.len())
            .map(|k| {
                let (a, c) = (ring[k], ring[(k + 1) % ring.len()]);
                (c[0] - a[0]).hypot(c[1] - a[1])
            })
            .sum();
        let (area, _, _) = self.walls_in_ring(ring, CLAIM_WALL_MARGIN_M);
        area >= CLAIM_WALL_COVER * perimeter * height
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

impl SolidSource for MeshSolids {
    fn tile(&self, key: TileKey, _buildings: &[u32]) -> TileSolids {
        let (min, max) = tile_rect(key);
        TileSolids { triangles: self.triangles_in(min, max), ..Default::default() }
    }

    fn name(&self) -> &'static str {
        "landmark_meshes"
    }
}

/// A late source: answers from the source set into it once one is
/// (`set`), and until then nothing, marking the tile incomplete. Clones share
/// the slot.
#[derive(Clone, Default)]
pub struct LateSolids {
    slot: std::sync::Arc<OnceLock<std::sync::Arc<dyn SolidSource>>>,
}

impl LateSolids {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the source (once; later calls are ignored).
    pub fn set(&self, source: std::sync::Arc<dyn SolidSource>) {
        let _ = self.slot.set(source);
    }

    pub fn is_set(&self) -> bool {
        self.slot.get().is_some()
    }
}

impl SolidSource for LateSolids {
    fn tile(&self, key: TileKey, buildings: &[u32]) -> TileSolids {
        match self.slot.get() {
            Some(s) => s.tile(key, buildings),
            None => TileSolids { incomplete: true, ..Default::default() },
        }
    }

    fn ready(&self) -> bool {
        self.slot.get().is_some_and(|s| s.ready())
    }

    fn ready_for(&self, key: TileKey) -> bool {
        self.slot.get().is_some_and(|s| s.ready_for(key))
    }

    fn late(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        self.slot.get().map_or("late", |s| s.name())
    }
}

/// The drawn solids' colliders carry this in `user_data` (no other tile
/// collider sets it), so a tool (the collision census) tells them from the
/// ground, the street and the prisms.
pub const SOLID_USER_DATA: u128 = 0x534f_4c49_44; // "SOLID"

/// The bit a box collider's source index starts at in its `user_data`
/// (over `SOLID_USER_DATA`; 0 there: no source named).
const SOLID_SOURCE_SHIFT: u32 = 64;

/// A drawn solid's `user_data`: `SOLID_USER_DATA`, and the index of its source
/// in `BuildingSet::solids` plus one over `SOLID_SOURCE_SHIFT`.
pub fn solid_user_data(source: Option<u8>) -> u128 {
    SOLID_USER_DATA | source.map_or(0, |s| (u128::from(s) + 1) << SOLID_SOURCE_SHIFT)
}

/// A collider's `user_data` marks a drawn solid.
pub fn is_solid(user_data: u128) -> bool {
    user_data & ((1u128 << SOLID_SOURCE_SHIFT) - 1) == SOLID_USER_DATA
}

/// The source index a drawn solid's `user_data` names.
pub fn solid_source(user_data: u128) -> Option<usize> {
    is_solid(user_data).then(|| (user_data >> SOLID_SOURCE_SHIFT) as usize).filter(|s| *s > 0).map(|s| s - 1)
}

/// The tile's boxes as compound colliders about the tile's centre `centre`
/// (f32 holds the city to a millimetre there), one per source (`sources`, by
/// box; named in its `user_data`) and kind: the supporting ones WORLD, the
/// rest WORLD | `VERTICAL_FACE`. Boxes thinner than `MIN_HALF_M` on an axis
/// are thickened to it (a sheet has no inside to resolve against).
pub fn box_colliders(boxes: &[SolidBox], sources: &[u8], centre: [f64; 2], friction: f32) -> Vec<Collider> {
    placed_box_colliders(boxes, sources, centre, friction).0
}

/// `box_colliders`, and where each box went: its collider in the list and its part there.
pub(crate) fn placed_box_colliders(boxes: &[SolidBox], sources: &[u8], centre: [f64; 2], friction: f32) -> (Vec<Collider>, Vec<Option<(u32, u32)>>) {
    let mut placed = vec![None; boxes.len()];
    let centre = centre.map(|c| f64::from(c as f32));
    let source = |i: usize| sources.get(i).copied();
    let mut keys: Vec<Option<u8>> = (0..boxes.len()).map(source).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut out = vec![];
    for (src, support) in keys.into_iter().flat_map(|k| [(k, true), (k, false)]) {
        let parts: Vec<(Pose, SharedShape)> = boxes
            .iter()
            .enumerate()
            .filter(|(i, b)| source(*i) == src && b.support == support && b.half.iter().all(|h| h.is_finite() && *h > 0.0))
            .enumerate()
            .map(|(part, (i, b))| {
                placed[i] = Some((out.len() as u32, part as u32));
                let pose = Pose::from_parts(
                    Vector::new((b.center[0] - centre[0]) as f32, b.center[1] as f32, (b.center[2] - centre[1]) as f32),
                    Rotation::from_rotation_y(b.yaw as f32),
                );
                let h = b.half.map(|h| h.max(MIN_HALF_M) as f32);
                (pose, SharedShape::cuboid(h[0], h[1], h[2]))
            })
            .collect();
        if parts.is_empty() {
            continue;
        }
        let group = if support { layer::WORLD } else { layer::WORLD | layer::VERTICAL_FACE };
        out.push(
            ColliderBuilder::compound(parts)
                .translation(Vector::new(centre[0] as f32, 0.0, centre[1] as f32))
                .friction(friction)
                .collision_groups(InteractionGroups::new(group, Group::ALL, InteractionTestMode::And))
                .user_data(solid_user_data(src))
                .build(),
        );
    }
    (out, placed)
}

/// Solids are kept up to this height over the ground they stand on: a
/// standing walker's capsule (`tuning::capsule`: two half heights and two
/// radii, 1.8 m). A pole's arm, a lamp's head and a shelter's roof over it
/// meet no body; the car's chassis is lower.
pub const SOLID_REACH_M: f64 = 2.0 * (crate::tuning::capsule::HALF_HEIGHT_M + crate::tuning::capsule::RADIUS_M);

/// A kit part whose drawn volume stands out of the record ring by no more than
/// this (m), and over its prism's top by no more, is the prism's: a sill's
/// lip, a jamb's 3 cm reveal. Past it the part gets a box of its own: a
/// capsule (0.35 m radius) meets the drawn part before the prism's wall.
pub const KIT_PART_OUTSIDE_M: f64 = 0.05;

/// A kit building's prism as play cooks it (eo-app solids.rs `KitSolids`, the
/// collision census): its record ring in plan, up to `top` (world y: the drawn
/// floor plus the storeys' wall top, parapet and coping, `envelope.roof_top`).
#[derive(Clone, Copy, Debug)]
pub struct KitPrism<'a> {
    pub ring: &'a [[f64; 2]],
    pub top: f64,
}

impl KitPrism<'_> {
    /// The prism holds a drawn part: every point within `KIT_PART_OUTSIDE_M`
    /// of the ring in plan and of the top. A part it does not hold (a stoop, a
    /// bay, a canopy, a sill's lip past a reveal, a gable or a tank over the
    /// roof) is a box of its own, whole: a body, a car or the camera meets the
    /// drawn part wherever it stands.
    pub fn holds(&self, points: &[[f64; 3]]) -> bool {
        points.iter().all(|q| {
            q[1] <= self.top + KIT_PART_OUTSIDE_M && (point_in_ring(q[0], q[2], self.ring) || crate::world::distance_to_ring(q[0], q[2], self.ring) <= KIT_PART_OUTSIDE_M)
        })
    }
}

/// The least half thickness a solid box is given (m): a thin plate (a sign
/// post's 3 cm pipe, a gate rail) stays a solid a capsule cannot tunnel at
/// walking speed in one fixed step (1.5 m/s x 1/60 s = 2.5 cm).
pub const MIN_HALF_M: f64 = 0.025;

/// A model's solid profile, in its own unit frame: boxes over height bands
/// (each [min x, min y, min z], [max x, max y, max z]), bottom up. A prop
/// instance scales and turns them (`profile_boxes`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profile {
    pub boxes: Vec<([f32; 3], [f32; 3])>,
}

/// Height bands a model's profile is cut into before like bands merge.
pub const PROFILE_BANDS: usize = 12;
/// Two neighbouring bands whose plan bounds differ by no more than this (m,
/// the model's frame) merge into one box: a pole's shaft is one box, its arm
/// another.
pub const PROFILE_MERGE_M: f32 = 0.03;

impl Profile {
    /// The profile of a model's triangles (its unit frame): each height band
    /// holds the plan bounds of the part of every triangle inside it (a pole's
    /// shaft, whose vertices are only at its ends, fills every band it spans).
    pub fn of(triangles: impl IntoIterator<Item = [[f32; 3]; 3]>) -> Self {
        let tris: Vec<[[f32; 3]; 3]> = triangles.into_iter().filter(|t| t.iter().flatten().all(|v| v.is_finite())).collect();
        if tris.is_empty() {
            return Self::default();
        }
        let y0 = tris.iter().flatten().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let y1 = tris.iter().flatten().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let step = ((y1 - y0) / PROFILE_BANDS as f32).max(f32::EPSILON);
        let mut bands: Vec<Option<([f32; 3], [f32; 3])>> = vec![None; PROFILE_BANDS];
        for t in &tris {
            let lo = t.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let hi = t.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            let first = (((lo - y0) / step) as usize).min(PROFILE_BANDS - 1);
            let last = (((hi - y0) / step) as usize).min(PROFILE_BANDS - 1);
            for (i, band) in bands.iter_mut().enumerate().take(last + 1).skip(first) {
                let (b0, b1) = (y0 + step * i as f32, y0 + step * (i + 1) as f32);
                for p in clip_to_band(t, b0, b1) {
                    let b = band.get_or_insert(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]));
                    for k in 0..3 {
                        b.0[k] = b.0[k].min(p[k]);
                        b.1[k] = b.1[k].max(p[k]);
                    }
                }
            }
        }
        let mut boxes: Vec<([f32; 3], [f32; 3])> = vec![];
        for b in bands.into_iter() {
            let Some((lo, hi)) = b else { continue };
            if let Some(last) = boxes.last_mut() {
                let alike = [0, 2].iter().all(|&k| (last.0[k] - lo[k]).abs() <= PROFILE_MERGE_M && (last.1[k] - hi[k]).abs() <= PROFILE_MERGE_M);
                if alike && lo[1] <= last.1[1] + PROFILE_MERGE_M {
                    for k in [0, 2] {
                        last.0[k] = last.0[k].min(lo[k]);
                        last.1[k] = last.1[k].max(hi[k]);
                    }
                    last.1[1] = last.1[1].max(hi[1]);
                    continue;
                }
            }
            boxes.push((lo, hi));
        }
        Self { boxes }
    }
}

/// The part of triangle `t` between heights `b0` and `b1` (its polygon's corners).
fn clip_to_band(t: &[[f32; 3]; 3], b0: f32, b1: f32) -> Vec<[f32; 3]> {
    let mut poly: Vec<[f32; 3]> = t.to_vec();
    for (limit, keep_above) in [(b0, true), (b1, false)] {
        let inside = |p: &[f32; 3]| if keep_above { p[1] >= limit } else { p[1] <= limit };
        let mut out = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            if inside(&a) {
                out.push(a);
            }
            if inside(&a) != inside(&b) {
                let f = (limit - a[1]) / (b[1] - a[1]);
                out.push([a[0] + (b[0] - a[0]) * f, limit, a[2] + (b[2] - a[2]) * f]);
            }
        }
        poly = out;
        if poly.is_empty() {
            break;
        }
    }
    poly
}

/// A placed model's solid boxes: its profile scaled by `scale` (x, y, z in the
/// model frame), turned by `yaw` (three.js) and set at `pos` (its origin), the
/// part over `top` (world y) cut off and a part entirely over it left out.
/// Boxes lower than `min_height` in all (a pad, a basin: the ground) give none.
pub fn profile_boxes(profile: &Profile, pos: [f64; 3], yaw: f64, scale: [f32; 3], top: f64, min_height: f64, out: &mut Vec<SolidBox>) {
    let s = scale.map(f64::from);
    let (sin, cos) = yaw.sin_cos();
    let span = profile.boxes.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, b| (a.0.min(b.0[1] as f64 * s[1]), a.1.max(b.1[1] as f64 * s[1])));
    if !(span.1 - span.0 >= min_height) {
        return;
    }
    for (lo, hi) in &profile.boxes {
        // scaled corners in the model frame (a negative scale flips an axis)
        let a = [lo[0] as f64 * s[0], lo[1] as f64 * s[1], lo[2] as f64 * s[2]];
        let b = [hi[0] as f64 * s[0], hi[1] as f64 * s[1], hi[2] as f64 * s[2]];
        let (x0, x1) = (a[0].min(b[0]), a[0].max(b[0]));
        let (y0, y1) = (a[1].min(b[1]) + pos[1], (a[1].max(b[1]) + pos[1]).min(top));
        let (z0, z1) = (a[2].min(b[2]), a[2].max(b[2]));
        if !(y1 > y0) {
            continue;
        }
        let (cx, cz) = ((x0 + x1) * 0.5, (z0 + z1) * 0.5);
        // three.js rotation.y: x' = x cos + z sin, z' = -x sin + z cos
        let (wx, wz) = (cx * cos + cz * sin, -cx * sin + cz * cos);
        out.push(SolidBox {
            center: [pos[0] + wx, (y0 + y1) * 0.5, pos[2] + wz],
            half: [(x1 - x0) * 0.5, (y1 - y0) * 0.5, (z1 - z0) * 0.5],
            yaw,
            support: false,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pole_shaft_is_one_box_under_its_arm() {
        // a 0.2 m square shaft 0..6 m (its four faces, vertices only at the ends), an arm 3 m out at 6..7 m
        let quad = |a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]| [[a, b, c], [a, c, d]];
        let mut tris = vec![];
        for (x0, z0, x1, z1) in [(-0.1f32, -0.1f32, 0.1f32, -0.1f32), (0.1, -0.1, 0.1, 0.1), (0.1, 0.1, -0.1, 0.1), (-0.1, 0.1, -0.1, -0.1)] {
            tris.extend(quad([x0, 0.0, z0], [x1, 0.0, z1], [x1, 6.0, z1], [x0, 6.0, z0]));
        }
        tris.extend(quad([-0.1, 6.0, -0.1], [0.1, 6.0, -0.1], [0.1, 7.0, 3.0], [-0.1, 7.0, 3.0]));
        let p = Profile::of(tris);
        // the shaft one box to the arm's band, the sloping arm its own over it
        assert!(p.boxes.len() >= 2 && p.boxes[0].1[1] >= 5.8 && (p.boxes[0].1[2] - 0.1).abs() < 1e-6, "{:?}", p.boxes);
        assert!(p.boxes[1..].iter().all(|b| b.0[1] >= 5.8), "{:?}", p.boxes);
        let mut out = vec![];
        profile_boxes(&p, [10.0, 2.0, 20.0], 0.0, [1.0; 3], 2.0 + 1.8, 0.1, &mut out);
        assert_eq!(out.len(), 1, "the arm is over the body: {out:?}");
        assert!((out[0].half[0] - 0.1).abs() < 1e-6 && (out[0].center[1] - 2.9).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn yaw_turns_local_z_the_three_js_way() {
        let p = Profile { boxes: vec![([-0.1, 0.0, 1.0], [0.1, 1.0, 1.2])] };
        let mut out = vec![];
        let yaw = std::f64::consts::FRAC_PI_2; // local +Z faces +X
        profile_boxes(&p, [0.0; 3], yaw, [1.0; 3], 10.0, 0.0, &mut out);
        assert!((out[0].center[0] - 1.1).abs() < 1e-6 && out[0].center[2].abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn a_kit_prism_holds_the_parts_inside_its_ring_and_under_its_top() {
        // a 10 m square, its roof with parapet and coping 20 m up
        let ring = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let k = KitPrism { ring: &ring, top: 20.0 };
        // a jamb's reveal on the ring line, under the parapet: the prism's
        assert!(k.holds(&[[5.0, 15.0, -0.03], [5.0, 16.0, 0.2]]));
        // a bay out of the ring, a gable or a tank over the parapet: a box of its own
        assert!(!k.holds(&[[5.0, 15.0, -0.6], [5.0, 18.0, 0.0]]));
        assert!(!k.holds(&[[5.0, 19.0, 5.0], [5.0, 21.5, 5.0]]));
    }

    #[test]
    fn each_source_gets_its_own_compound_named_in_its_user_data() {
        let b = |x: f64, support: bool| SolidBox { center: [x, 0.5, 0.0], half: [0.2, 0.5, 0.2], yaw: 0.0, support };
        let boxes = [b(1.0, false), b(2.0, true), b(3.0, false), b(4.0, false)];
        let colliders = box_colliders(&boxes, &[0, 0, 2, 2], [0.0, 0.0], 0.5);
        let named: Vec<(Option<usize>, usize)> = colliders.iter().map(|c| (solid_source(c.user_data), c.shape().as_compound().unwrap().shapes().len())).collect();
        // source 0: a support compound and a wall compound; source 2: its walls
        assert_eq!(named, vec![(Some(0), 1), (Some(0), 1), (Some(2), 2)]);
        assert!(colliders.iter().all(|c| is_solid(c.user_data)));
        assert!(is_solid(solid_user_data(None)) && solid_source(solid_user_data(None)).is_none());
        assert!(!is_solid(0) && !is_solid(SOLID_USER_DATA + 1));
    }

    #[test]
    fn mesh_solids_give_a_tile_the_triangles_that_touch_it() {
        let mut m = MeshSolids::new();
        // one triangle across the seam x = 128
        m.push(&[120.0, 0.0, 10.0, 136.0, 0.0, 10.0, 130.0, 5.0, 12.0], &[0, 1, 2]);
        assert_eq!(m.tile(TileKey { x: 0, z: 0 }, &[]).triangles.len(), 1);
        assert_eq!(m.tile(TileKey { x: 1, z: 0 }, &[]).triangles.len(), 1);
        assert_eq!(m.tile(TileKey { x: 2, z: 0 }, &[]).triangles.len(), 0);
    }
}
