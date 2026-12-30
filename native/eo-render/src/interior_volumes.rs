//! Data-driven multi-volume interior lighting, sealing, depth haze, and parallax
//! reflection system (`--interior-volumes` / `--no-interior-volumes`,
//! `interior_volumes.wgsl`, Group 1 binding 25 `lx_interiors`).
//!
//! Replaces bespoke single-enclosure hardcoding with up to [`MAX_INTERIOR_VOLUMES`]
//! oriented 3D volumes shared across subway stations, retail interiors, covered
//! bridge decks/plazas, conservatories, and open arcades. When zero volumes are
//! active (or `--no-interior-volumes` is selected), `LookUniform::lx[20].w` stays
//! `0.0` so outdoor frames pay zero storage-buffer reads.

use crate::look::InteriorEnclosure;

/// Maximum active [`InteriorVolume`] records uploaded to `@group(1) @binding(25)`.
pub const MAX_INTERIOR_VOLUMES: usize = 32;

/// Seal outdoor direct sun & rim light inside the volume.
pub const IV_SEAL_SUN: u32 = 1 << 0;
/// Seal/attenuate outdoor sky IBL & marine-layer fog inside the volume.
pub const IV_SEAL_SKY: u32 = 1 << 1;
/// Replace outdoor marine fog with exponential interior depth haze (`haze_params`).
pub const IV_DEPTH_HAZE: u32 = 1 << 2;
/// Enable close-range 4 mm..45 cm crevice GTAO in `surfaces_ao.wgsl`.
pub const IV_MICRO_AO: u32 = 1 << 3;
/// Enable box-parallax local cubemap reflection lookup via `probe_grid.wgsl`.
pub const IV_PARALLAX_PROBE: u32 = 1 << 4;
/// Enable Karis linear-tube representative-point speculars & screen-space interior shadow.
pub const IV_TUBE_SPEC: u32 = 1 << 5;

/// Portal open-side mask bits (`InteriorVolume::portal_rect[2]`).
pub const IV_PORTAL_FRONT: u32 = 1 << 0;
pub const IV_PORTAL_BACK: u32 = 1 << 1;
pub const IV_PORTAL_LEFT: u32 = 1 << 2;
pub const IV_PORTAL_RIGHT: u32 = 1 << 3;
/// Translucent glass roof / canopy partial filter: `portal_rect[0]` = `sky_seal` (`0..1`),
/// `portal_rect[1]` = `sun_seal` (`0..1`).
pub const IV_PORTAL_TRANSLUCENT_ROOF: u32 = 1 << 4;
// Explicit side ownership distinguishes an empty open-side mask (walls)
// from an old roof-only record (unspecified sides). No extra GPU fields.
const IV_ROOF_SIDES: u32 = 1 << 5;
const IV_SIDES: u32 = IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT;

/// High flag bit OR'd into `GpuShopLight::kind` to promote a key interior practical
/// (e.g. Embarcadero concourse/atrium/platform hero bay, Conservatory dome uplight,
/// GGB Toll Plaza canopy downlight) to allocate a cached shadow-map tile in
/// `lx_light_shadow_atlas` (`light_shadow.wgsl::ls_is_lamp`).
pub const INTERIOR_SHADOW_FLAG: u32 = 0x10000;

/// Frame light `SkyLight::kind` emitted by `sky_lights.wgsl::lt_interior_shop` for
/// shadow-flagged interior practicals (`INTERIOR_SHADOW_FLAG`). Distinct from
/// `SHOP_LIGHT_KIND (4)`, `BOUNCE (5)`, `SIGNAL (6)`, `REAR (7)`, `CAR_REAR (8)`,
/// `NEON/GL (9)`, and `GL_DECK (10)`.
pub const INTERIOR_SHADOW_LIGHT_KIND: u32 = 11;

/// WGSL definitions & evaluator (`interior_volumes.wgsl`).
pub const WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("interior_volumes.wgsl"));

/// One oriented 3D interior lighting volume (128 bytes = 8 x `vec4<f32>`),
/// matching `struct InteriorVolume` in `interior_volumes.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InteriorVolume {
    /// `[origin_x, origin_z, width_x, depth_z]` (world metres).
    pub origin_extent: [f32; 4],
    /// `[inv_across_x, inv_across_z, inv_back_x, inv_back_z]` (world XZ -> local `[0..width_x] x [0..depth_z]`).
    pub inv_basis: [f32; 4],
    /// `[floor_y, ceil_y, flags_bits_f32, portal_fade_m]`.
    pub y_bounds_flags: [f32; 4],
    /// `[u0, u1, side_mask_f32, reach_m]` (open portal sides or translucent roof filter).
    pub portal_rect: [f32; 4],
    /// `[bounce_r, bounce_g, bounce_b, base_irrad]` (`base_irrad <= 0.0` derives from exposure/rig).
    pub ambient_floor: [f32; 4],
    /// `[haze_r, haze_g, haze_b, density_per_m]` (`IV_DEPTH_HAZE`).
    pub haze_params: [f32; 4],
    /// `[min_x, min_y, min_z, probe_slot_f32]` (`< 0.0`: auto-select active probes inside box).
    pub probe_box_min: [f32; 4],
    /// `[max_x, max_y, max_z, exposure_target]`.
    pub probe_box_max: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<InteriorVolume>() == 128);

/// Four world-space boxes packed by axis for a single vector test in the
/// surface and ray-hit shaders. The narrow phase still sees the original
/// volumes in their original order. An empty first interval disables rejection.
pub(crate) type InteriorBounds = [[f32; 4]; 6];

pub(crate) fn interior_bounds(active: &[InteriorVolume]) -> InteriorBounds {
    use glam::Vec3;
    let mut boxes = [(Vec3::ZERO, Vec3::ZERO); 4];
    let mut used = 0;
    for v in active {
        let [ox, oz, w, d] = v.origin_extent;
        let [a, b, c, e] = v.inv_basis;
        let det = a * e - b * c;
        // Singular or ill-conditioned input must never hide a volume.
        if !det.is_finite() || det.abs() <= 1e-4 * (a.abs() + b.abs()).max(1.) * (c.abs() + e.abs()).max(1.) {
            return [[0.; 4]; 6];
        }
        // Transform the padded local rectangle back to world space. Both
        // evaluators allow up to 0.35 m behind a wall and 0.15 m above a
        // ceiling. Round outward to half a metre before the inverse transform.
        let x = Vec3::new(e, 0., -c) / det;
        let z = Vec3::new(-b, 0., a) / det;
        let center = Vec3::new(ox, 0., oz) + (x * w + z * d) * 0.5;
        let radius = (x.abs() * (w + 1.) + z.abs() * (d + 1.)) * 0.5;
        let [floor, ceiling, _, fade] = v.y_bounds_flags;
        let lo = (center - radius).with_y(floor - fade.max(0.05)) - Vec3::splat(0.5);
        let hi = (center + radius).with_y(ceiling) + Vec3::splat(0.5);
        if !lo.is_finite() || !hi.is_finite() || !lo.cmple(hi).all() {
            return [[0.; 4]; 6];
        }
        if used < boxes.len() {
            boxes[used] = (lo, hi);
            used += 1;
        } else {
            // Grow the box whose surface area increases least. Repack only
            // when the set of visible or ray-reachable rooms changes.
            let area = |v: Vec3| v.x * v.y + v.y * v.z + v.x * v.z;
            let growth = |&(l, h): &(Vec3, Vec3)| area(h.max(hi) - l.min(lo)) - area(h - l);
            let (l, h) = boxes.iter_mut().min_by(|p, q| growth(p).total_cmp(&growth(q))).unwrap();
            *l = l.min(lo);
            *h = h.max(hi);
        }
    }
    let mut rows = [[0.; 4]; 6];
    for (i, (lo, hi)) in boxes.into_iter().enumerate() {
        for axis in 0..3 {
            rows[axis * 2][i] = lo[axis];
            rows[axis * 2 + 1][i] = hi[axis];
        }
    }
    rows
}

/// How far past a room's side to look for what stands there, m.
const PAST_M: f32 = 0.3;
/// What rounding leaves between two pieces that meet, m.
const SEAM_M: f32 = 0.005;

/// The height over a floor that every standing eye is under, m.
const UNDER_CEILING_M: f32 = 2.2;

/// How far inside the rooms the eye stands, for all that follows the camera indoors (the meter, the
/// shadows' lift, the white): 0 in none. No step on any way in: a step in from an open side, and
/// where the eye is under a street (`street`: its height there) down from the top of the highest
/// room, which the stairs come in by.
pub fn eye_share(rooms: &[InteriorVolume], eye: [f32; 3], street: Option<f32>) -> f32 {
    let from_above = |v: &InteriorVolume| street.is_some_and(|y| v.y_bounds_flags[1] < y) && ![0.1, 0.6].iter().any(|up| {
        let p = [eye[0], v.y_bounds_flags[1] + up, eye[2]];
        rooms.iter().any(|r| r.contains(p))
    });
    // (pieces of one deck end to end: from one into the next is no way out)
    let share = |(i, v): (usize, &InteriorVolume)| {
        match v.share_by(eye, |p| rooms.iter().enumerate().any(|(k, r)| k != i && r.contains(p))) {
            s if s > 0.0 && from_above(v) => s * v.from_above(eye),
            s => s,
        }
    };
    rooms.iter().enumerate().map(share).fold(0.0, f32::max)
}

impl InteriorVolume {
    /// Build an oriented interior volume from a ground-floor origin and basis vectors
    /// (`across_xz`, `back_xz`: world XZ per local metre), local extent `[width_x, depth_z]`,
    /// vertical bounds `[floor_y, ceil_y]`, and `IV_*` bitflags.
    /// Returns `None` for a degenerate basis, non-positive extent, or `ceil_y <= floor_y`.
    pub fn from_basis(
        origin_xz: [f64; 2],
        across_xz: [f64; 2],
        back_xz: [f64; 2],
        extent_xz: [f64; 2],
        floor_y: f64,
        ceil_y: f64,
        flags: u32,
    ) -> Option<Self> {
        let det = across_xz[0] * back_xz[1] - across_xz[1] * back_xz[0];
        if det.abs() < 1e-9 || extent_xz[0] <= 0.0 || extent_xz[1] <= 0.0 || ceil_y <= floor_y {
            return None;
        }
        let inv_across = [(back_xz[1] / det) as f32, (-back_xz[0] / det) as f32];
        let inv_back = [(-across_xz[1] / det) as f32, (across_xz[0] / det) as f32];
        let corners = [
            [origin_xz[0], origin_xz[1]],
            [origin_xz[0] + across_xz[0] * extent_xz[0], origin_xz[1] + across_xz[1] * extent_xz[0]],
            [origin_xz[0] + back_xz[0] * extent_xz[1], origin_xz[1] + back_xz[1] * extent_xz[1]],
            [
                origin_xz[0] + across_xz[0] * extent_xz[0] + back_xz[0] * extent_xz[1],
                origin_xz[1] + across_xz[1] * extent_xz[0] + back_xz[1] * extent_xz[1],
            ],
        ];
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
        for c in corners {
            min_x = min_x.min(c[0]);
            max_x = max_x.max(c[0]);
            min_z = min_z.min(c[1]);
            max_z = max_z.max(c[1]);
        }
        Some(Self {
            origin_extent: [origin_xz[0] as f32, origin_xz[1] as f32, extent_xz[0] as f32, extent_xz[1] as f32],
            inv_basis: [inv_across[0], inv_across[1], inv_back[0], inv_back[1]],
            y_bounds_flags: [floor_y as f32, ceil_y as f32, flags as f32, 0.25],
            portal_rect: [0.0; 4],
            ambient_floor: [1.0, 0.99, 0.96, 0.0],
            haze_params: [0.0; 4],
            probe_box_min: [min_x as f32, floor_y as f32, min_z as f32, -1.0],
            probe_box_max: [max_x as f32, ceil_y as f32, max_z as f32, 0.0],
        })
    }

    /// Thin compatibility constructor feeding a legacy Bay Market [`InteriorEnclosure`]
    /// (`24 x 24 m` ground floor with Howard St front glass/door + 2nd St left glass)
    /// into `InteriorVolume[0]`.
    pub fn from_enclosure(enc: InteriorEnclosure) -> Self {
        let ia = enc.inv_across_xz;
        let ib = enc.inv_back_xz;
        let inv_det = ia[0] * ib[1] - ia[1] * ib[0];
        let (across, back) = if inv_det.abs() > 1e-9 {
            ([ib[1] / inv_det, -ia[1] / inv_det], [-ib[0] / inv_det, ia[0] / inv_det])
        } else {
            ([1.0, 0.0], [0.0, 1.0])
        };
        let ox = enc.origin_xz[0];
        let oz = enc.origin_xz[1];
        let corners = [
            [ox, oz],
            [ox + across[0] * 24.0, oz + across[1] * 24.0],
            [ox + back[0] * 24.0, oz + back[1] * 24.0],
            [ox + across[0] * 24.0 + back[0] * 24.0, oz + across[1] * 24.0 + back[1] * 24.0],
        ];
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
        for c in corners {
            min_x = min_x.min(c[0]);
            max_x = max_x.max(c[0]);
            min_z = min_z.min(c[1]);
            max_z = max_z.max(c[1]);
        }
        Self {
            origin_extent: [ox, oz, 24.0, 24.0],
            inv_basis: [ia[0], ia[1], ib[0], ib[1]],
            y_bounds_flags: [
                enc.floor_y,
                enc.ceiling_y,
                (IV_SEAL_SUN | IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE | IV_TUBE_SPEC) as f32,
                0.25,
            ],
            // Front (Howard St, open door around lx = 12 m) + left (2nd St glass).
            portal_rect: [10.6, 13.4, (IV_PORTAL_FRONT | IV_PORTAL_LEFT) as f32, 3.8],
            ambient_floor: [1.01, 0.99, 0.94, 0.0],
            haze_params: [0.0; 4],
            probe_box_min: [min_x, enc.floor_y, min_z, -1.0],
            probe_box_max: [max_x, enc.ceiling_y, max_z, 0.0],
        }
    }

    pub fn with_portal(mut self, u0: f32, u1: f32, side_mask: u32, reach_m: f32) -> Self {
        self.portal_rect = [u0, u1, side_mask as f32, reach_m];
        self
    }

    /// Legacy canopy filter. Use `with_skylight` or `with_roof_sides` when wall coverage is known.
    pub fn with_translucent_roof(mut self, sky_seal: f32, sun_seal: f32) -> Self {
        self.portal_rect = [sky_seal.clamp(0.0, 1.0), sun_seal.clamp(0.0, 1.0), IV_PORTAL_TRANSLUCENT_ROOF as f32, 0.0];
        self
    }

    /// Roof filter over four solid walls. Seal coefficients run from clear (0) to opaque (1).
    pub fn with_skylight(self, sky_seal: f32, sun_seal: f32) -> Self {
        self.with_roof_sides(sky_seal, sun_seal, 0)
    }

    /// Roof filter with independent full-side openings, specified by the
    /// IV_PORTAL_FRONT/BACK/LEFT/RIGHT bits. The side fade is independent of
    /// both roof coefficients, including when a roof closes completely.
    pub fn with_roof_sides(self, sky_seal: f32, sun_seal: f32, open_sides: u32) -> Self {
        let mut v = self.with_translucent_roof(sky_seal, sun_seal);
        v.portal_rect[2] = (IV_PORTAL_TRANSLUCENT_ROOF | IV_ROOF_SIDES | (open_sides & IV_SIDES)) as f32;
        v
    }

    pub(crate) fn for_lighting(mut self, enclosed: bool) -> Self {
        // Off restores the original canopy record. Only legacy roof-only
        // records infer a sealed box from an exactly opaque roof.
        if !enclosed && (self.portal_rect[2] as u32 & IV_ROOF_SIDES) != 0 && (self.portal_rect[2] as u32 & IV_PORTAL_TRANSLUCENT_ROOF) != 0 {
            self.portal_rect[2] = IV_PORTAL_TRANSLUCENT_ROOF as f32;
        }
        let both = IV_SEAL_SKY | IV_SEAL_SUN;
        if enclosed && self.flags() & both == both
            && self.portal_rect[2] == IV_PORTAL_TRANSLUCENT_ROOF as f32
            && self.portal_rect[0] == 1. && self.portal_rect[1] == 1.
        {
            self.portal_rect = [0.; 4];
        }
        self
    }

    pub fn with_portal_fade(mut self, fade_m: f32) -> Self {
        self.y_bounds_flags[3] = fade_m.max(0.05);
        self
    }

    pub fn with_ambient_floor(mut self, rgb: [f32; 3], base_irrad: f32) -> Self {
        // (`--true-sources`) no light under the lamps': true_sources_rooms.rs
        let base = if crate::true_sources_rooms::on() { 0.0 } else { base_irrad };
        self.ambient_floor = [rgb[0], rgb[1], rgb[2], base];
        self
    }

    pub fn with_haze(mut self, rgb: [f32; 3], density_per_m: f32) -> Self {
        self.haze_params = [rgb[0], rgb[1], rgb[2], density_per_m.max(0.0)];
        self
    }

    pub fn with_probe_box(mut self, min: [f32; 3], max: [f32; 3], probe_slot: f32) -> Self {
        self.probe_box_min = [min[0], min[1], min[2], probe_slot];
        self.probe_box_max[0] = max[0];
        self.probe_box_max[1] = max[1];
        self.probe_box_max[2] = max[2];
        self
    }

    pub fn with_exposure_target(mut self, exposure: f32) -> Self {
        self.probe_box_max[3] = exposure;
        self
    }

    pub fn flags(&self) -> u32 {
        self.y_bounds_flags[2].max(0.0).round() as u32
    }

    /// World XZ to local `(lx, lz)` in metres.
    pub fn world_to_local(&self, world_xz: [f32; 2]) -> [f32; 2] {
        let dx = world_xz[0] - self.origin_extent[0];
        let dz = world_xz[1] - self.origin_extent[1];
        [
            dx * self.inv_basis[0] + dz * self.inv_basis[1],
            dx * self.inv_basis[2] + dz * self.inv_basis[3],
        ]
    }

    /// Whether a world 3D point lies inside this volume's local box.
    pub fn contains(&self, world: [f32; 3]) -> bool {
        let [lx, lz] = self.world_to_local([world[0], world[2]]);
        lx >= 0.0
            && lx <= self.origin_extent[2]
            && lz >= 0.0
            && lz <= self.origin_extent[3]
            && world[1] >= self.y_bounds_flags[0]
            && world[1] <= self.y_bounds_flags[1]
    }

    /// (`--indoor-meter`) How far the camera's meter takes the light in here for the street's: 0
    /// outside, 1 from a step in from every open side.
    pub fn meter_share(&self, eye: [f32; 3]) -> f32 {
        self.share_by(eye, |_| false)
    }

    /// The same, where `goes_on` says of a point past one of the open sides whether it is covered too.
    fn share_by(&self, eye: [f32; 3], goes_on: impl Fn([f32; 3]) -> bool) -> f32 {
        let [x, z] = self.world_to_local([eye[0], eye[2]]);
        let [floor, top, ..] = self.y_bounds_flags;
        let [.., w, d] = self.origin_extent;
        // (a hair over the sides: two pieces end to end leave no gap between them)
        let on = |at: f32, end: f32| (-SEAM_M..=end + SEAM_M).contains(&at);
        if !on(x, w) || !on(z, d) || !(floor..=top).contains(&eye[1]) {
            return 0.0;
        }
        let (open, step) = self.ways_out();
        [(IV_PORTAL_FRONT, z, [x, -PAST_M]), (IV_PORTAL_BACK, d - z, [x, d + PAST_M]), (IV_PORTAL_LEFT, x, [-PAST_M, z]), (IV_PORTAL_RIGHT, w - x, [w + PAST_M, z])]
            .into_iter()
            .filter(|(side, m, past)| open & side != 0 && *m < step && !self.to_world(*past).is_some_and(|[x, z]| goes_on([x, eye[1], z])))
            .map(|(_, m, _)| eo_look::math::smoothstep(0.0, f64::from(step), f64::from(m)) as f32)
            .fold(1.0, f32::min)
    }

    /// The open sides, and over how many metres in from one the street turns into the room.
    fn ways_out(&self) -> (u32, f32) {
        let declared = self.portal_rect[2].max(0.0).round() as u32 & IV_SIDES;
        if declared != 0 || self.walled() {
            return (declared, crate::indoor_meter::STEP_M);
        }
        // An arcade, a canopy, a deck under a deck: no wall and no door, so every side is a way out,
        // and one is in it as far as its light is (`weight_for`'s fade).
        let [.., w, d] = self.origin_extent;
        (IV_SIDES, self.y_bounds_flags[3].max(crate::indoor_meter::STEP_M).min(w.min(d) * 0.25))
    }

    /// Local `(lx, lz)` to world XZ: the inverse of `inv_basis`.
    fn to_world(&self, [lx, lz]: [f32; 2]) -> Option<[f32; 2]> {
        let [a, b, c, e] = self.inv_basis;
        let det = a * e - b * c;
        (det.abs() >= 1e-9).then(|| [self.origin_extent[0] + (e * lx - b * lz) / det, self.origin_extent[1] + (a * lz - c * lx) / det])
    }

    /// Whether walls close it all round and light and eye leave it by none: both seals whole, no side
    /// declared open, no roof that lets light in (a station's level).
    fn walled(&self) -> bool {
        let both = IV_SEAL_SUN | IV_SEAL_SKY;
        self.portal_rect[2].max(0.0).round() as u32 == 0 && self.flags() & both == both
    }

    /// How far down from its top an eye has come in, 0..1: by a stair through the ceiling one is in
    /// the room only by and by. All of it at a standing eye's height, however low the room.
    fn from_above(&self, eye: [f32; 3]) -> f32 {
        let [floor, top, ..] = self.y_bounds_flags;
        let way = (top - floor - UNDER_CEILING_M).max(0.05);
        eo_look::math::smoothstep(0.0, f64::from(way), f64::from(top - eye[1])) as f32
    }

    /// (`--room-exposure`) 0..1: how far an eye at a door is looking into this room: its nearest
    /// wall within reach (all of it at 2.5 m, none from 6 m) and in the middle of the frame (all
    /// within 12 deg of `forward`, none past 35). In the room the eye's share counts (the caller takes
    /// this for what is left of it), so inside an open side it goes on without a step, and past that
    /// it is none.
    pub fn doorway_weight(&self, eye: [f32; 3], forward: [f32; 3]) -> f32 {
        use eo_look::math::smoothstep;
        let [x, z] = self.world_to_local([eye[0], eye[2]]);
        let [.., w, d] = self.origin_extent;
        let [floor, top, ..] = self.y_bounds_flags;
        // over its ceiling there is no door to look in at
        if w <= 0.0 || d <= 0.0 || (eye[1] > top && (0.0..=w).contains(&x) && (0.0..=d).contains(&z)) {
            return 0.0;
        }
        let (open, step) = self.ways_out();
        // how the way in goes, across and back: off the wall one stands before, or in from the open
        // side one has come through
        let off = [x.clamp(0.0, w) - x, z.clamp(0.0, d) - z];
        let gap = off[0].hypot(off[1]);
        let way = if gap > 0.0 {
            [off[0] / gap, off[1] / gap]
        } else {
            let came = [(IV_PORTAL_FRONT, z, [0.0, 1.0]), (IV_PORTAL_BACK, d - z, [0.0, -1.0]), (IV_PORTAL_LEFT, x, [1.0, 0.0]), (IV_PORTAL_RIGHT, w - x, [-1.0, 0.0])]
                .into_iter()
                .filter(|(side, m, _)| open & side != 0 && *m < step)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            match came {
                Some((_, _, way)) => way,
                None => return 0.0,
            }
        };
        let up = eye[1].clamp(floor, top) - eye[1];
        let dist = gap.hypot(up);
        if dist >= 6.0 {
            return 0.0;
        }
        // From afar one looks at the wall's nearest point. At the door that point says nothing (it was
        // taken for "looking in" whichever way one looked, so the picture jumped on the way out): there
        // it is the room beyond it.
        let deep = (step + 1.0) * (1.0 - smoothstep(0.5, 2.0, f64::from(dist)) as f32);
        let Some([px, pz]) = self.to_world([x + off[0] + way[0] * deep, z + off[1] + way[1] * deep]) else {
            return 0.0;
        };
        let to = [px - eye[0], up, pz - eye[2]];
        let len = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt().max(1e-6);
        let facing = (to[0] * forward[0] + to[1] * forward[1] + to[2] * forward[2]) / len;
        let near = 1.0 - smoothstep(2.5, 6.0, f64::from(dist));
        (near * smoothstep(35f64.to_radians().cos(), 12f64.to_radians().cos(), f64::from(facing))) as f32
    }

    /// CPU mirror of `look_common.wgsl::iv_box_weight`.
    pub fn eval_weight(&self, world: [f32; 3]) -> f32 {
        self.weight_for(world, crate::look::shader_features().enclosed_light)
    }

    pub(crate) fn weight_for(&self, world: [f32; 3], enclosed: bool) -> f32 {
        fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        let floor_y = self.y_bounds_flags[0];
        let ceil_y = self.y_bounds_flags[1];
        let fade = self.y_bounds_flags[3].max(0.05);
        if world[1] < floor_y - fade || world[1] > ceil_y + 0.10 {
            return 0.0;
        }
        let w = self.origin_extent[2];
        let d = self.origin_extent[3];
        if w <= 0.0 || d <= 0.0 {
            return 0.0;
        }
        let [lx, lz] = self.world_to_local([world[0], world[2]]);
        let side_mask = self.for_lighting(enclosed).portal_rect[2].max(0.0).round() as u32;
        let flags = self.flags();
        let closed_box = side_mask == 0 && (flags & (IV_SEAL_SUN | IV_SEAL_SKY)) == (IV_SEAL_SUN | IV_SEAL_SKY);
        let explicit_roof = side_mask & IV_ROOF_SIDES != 0;
        let portal_box = enclosed && (explicit_roof || (side_mask & IV_SIDES != 0
            && (flags & (IV_SEAL_SUN | IV_SEAL_SKY)) == (IV_SEAL_SUN | IV_SEAL_SKY)));
        let wall_pad = if closed_box { 0.35 } else if portal_box { 0.05 } else { 0.0 };
        if lx < -wall_pad || lx > w + wall_pad || lz < -wall_pad || lz > d + wall_pad {
            return 0.0;
        }
        let (in_y, in_box) = if closed_box {
            (
                smoothstep(floor_y - fade, floor_y - 0.02, world[1])
                    * (1.0 - smoothstep(if enclosed { ceil_y } else { ceil_y - 0.04 }, ceil_y + 0.10, world[1])),
                smoothstep(-0.35, 0.0, lx)
                    * (1.0 - smoothstep(w, w + 0.35, lx))
                    * smoothstep(-0.35, 0.0, lz)
                    * (1.0 - smoothstep(d, d + 0.35, lz)),
            )
        } else if portal_box {
            let edge = fade.min(w.min(d) * 0.25);
            let side = |s, distance| if side_mask & s != 0 {
                smoothstep(0., edge, distance)
            } else {
                smoothstep(-0.05, 0., distance)
            };
            (
                smoothstep(floor_y - fade, floor_y - 0.02, world[1]) * (1. - smoothstep(ceil_y, ceil_y + 0.05, world[1])),
                side(IV_PORTAL_LEFT, lx) * side(IV_PORTAL_RIGHT, w - lx)
                    * side(IV_PORTAL_FRONT, lz) * side(IV_PORTAL_BACK, d - lz),
            )
        } else {
            let edge = fade.min(w.min(d) * 0.25);
            (
                smoothstep(floor_y - fade, floor_y - 0.02, world[1])
                    * (1.0 - smoothstep(ceil_y - (fade * 0.5).min(0.14), ceil_y + 0.05, world[1])),
                smoothstep(0.0, edge, lx)
                    * (1.0 - smoothstep(w - edge, w, lx))
                    * smoothstep(0.0, edge, lz)
                    * (1.0 - smoothstep(d - edge, d, lz)),
            )
        };
        let base = in_y * in_box;
        if base <= 1e-4 {
            return 0.0;
        }
        // Roof xy are filter coefficients, never a doorway interval.
        let open_sides = side_mask & IV_SIDES;
        if open_sides == 0 || explicit_roof {
            return base;
        }
        let reach = self.portal_rect[3].max(0.5);
        let (u0, u1) = (self.portal_rect[0], self.portal_rect[1]);
        let mut depth_w = 1.0f32;
        if (open_sides & IV_PORTAL_FRONT) != 0 {
            let door_w = if u1 > u0 {
                smoothstep(u0 - 1.2, u0, lx) * (1.0 - smoothstep(u1, u1 + 1.2, lx))
            } else {
                0.0
            };
            let z_reach = reach * 0.76 + (reach - reach * 0.76) * door_w;
            depth_w *= smoothstep(0.12, z_reach.max(0.25), lz);
        }
        if (open_sides & IV_PORTAL_BACK) != 0 {
            depth_w *= smoothstep(0.12, reach.max(0.25), d - lz);
        }
        if (open_sides & IV_PORTAL_LEFT) != 0 {
            depth_w *= smoothstep(0.12, (reach * 0.72).max(0.25), lx);
        }
        if (open_sides & IV_PORTAL_RIGHT) != 0 {
            depth_w *= smoothstep(0.12, (reach * 0.72).max(0.25), w - lx);
        }
        base * (0.35 + 0.65 * depth_w)
    }

    /// Effective `(seal_sun, seal_sky)` at `world`, matching `interior_volumes.wgsl::iv_eval`.
    pub fn eval_seals(&self, world: [f32; 3]) -> (f32, f32) {
        let w = self.eval_weight(world);
        if w <= 0.0 {
            return (0.0, 0.0);
        }
        let flags = self.flags();
        let side_mask = self.portal_rect[2].max(0.0).round() as u32;
        let (mut sun_k, mut sky_k) = (
            if (flags & IV_SEAL_SUN) != 0 { 1.0 } else { 0.0 },
            if (flags & IV_SEAL_SKY) != 0 { 1.0 } else { 0.0 },
        );
        if (side_mask & IV_PORTAL_TRANSLUCENT_ROOF) != 0 {
            sky_k = self.portal_rect[0].clamp(0.0, 1.0);
            sun_k = self.portal_rect[1].clamp(0.0, 1.0);
        }
        (w * sun_k, w * sky_k)
    }
}

/// WGSL source gated behind `// sf:INTERIOR_VOLUMES+` (or `// sf:INTERIOR_VOLUMES_ALL+` for compute/RT).
pub fn wgsl() -> String {
    format!("\n// sf:INTERIOR_VOLUMES+\n{WGSL}\n// sf:end\n")
}

/// WGSL source gated behind `// sf:INTERIOR_VOLUMES_ALL+` (for `surfaces_ao.wgsl` and RT passes).
pub fn wgsl_all() -> String {
    format!("\n// sf:INTERIOR_VOLUMES_ALL+\n{WGSL}\n// sf:end\n")
}

/// Create the fixed-capacity GPU storage buffer holding up to [`MAX_INTERIOR_VOLUMES`] records
/// (plus 1 zero sentinel row so AGX non-uniform `+ nu` indexing never reads past the allocation).
pub fn create_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    let bytes = ((MAX_INTERIOR_VOLUMES + 1) * std::mem::size_of::<InteriorVolume>()) as u64;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("interior-volumes"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// `interior_volumes.wgsl` `iv_sealed_holds`, mirrored.
#[cfg(test)]
fn sealed_holds(v: &InteriorVolume, p: [f32; 3], m: f32) -> bool {
    let (yb, oe, ib) = (v.y_bounds_flags, v.origin_extent, v.inv_basis);
    if p[1] < yb[0] - m.max(0.05) || p[1] > yb[1] + m + 0.1 || (yb[2].max(0.0).round() as u32 & IV_SEAL_SKY) == 0 {
        return false;
    }
    let d = [p[0] - oe[0], p[2] - oe[1]];
    let q = [d[0] * ib[0] + d[1] * ib[1], d[0] * ib[2] + d[1] * ib[3]];
    oe[2] > 0.0 && oe[3] > 0.0 && q[0] >= -m && q[1] >= -m && q[0] <= oe[2] + m && q[1] <= oe[3] + m
}

/// `iv_through_opening`, mirrored (`IV_ROOM_BASE` is room_base.rs's).
#[cfg(test)]
fn through_opening(v: &InteriorVolume, a: [f32; 3], b: [f32; 3]) -> bool {
    let (yb, oe, ib) = (v.y_bounds_flags, v.origin_extent, v.inv_basis);
    if yb[2].max(0.0).round() as u32 & crate::room_base::IV_ROOM_BASE == 0 {
        return false;
    }
    let local = |p: [f32; 3]| {
        let d = [p[0] - oe[0], p[2] - oe[1]];
        [d[0] * ib[0] + d[1] * ib[1], p[1], d[0] * ib[2] + d[1] * ib[3]]
    };
    let (p, q) = (local(a), local(b));
    let d: [f32; 3] = std::array::from_fn(|k| q[k] - p[k]);
    let (lo, hi) = ([0.0, yb[0], 0.0], [oe[2], yb[1], oe[3]]);
    let t: [f32; 3] = std::array::from_fn(|k| if d[k].abs() > 1e-6 { ((if d[k] > 0.0 { hi[k] } else { lo[k] }) - p[k]) / d[k] } else { 2.0 });
    let out = t[0].min(t[1]).min(t[2]);
    if out > 1.0 || t[1] <= t[0].min(t[2]) {
        return false;
    }
    let side = if t[2] < t[0] { usize::from(d[2] > 0.0) } else { 2 + usize::from(d[0] > 0.0) };
    if v.portal_rect[2].max(0.0).round() as u32 & (1 << side) == 0 {
        return false;
    }
    let hit: [f32; 3] = std::array::from_fn(|k| p[k] + d[k] * out.max(0.0));
    let (span, tall) = (v.haze_params[side] as u32, v.probe_box_max[3] as u32);
    let along = if side >= 2 { hit[2] / oe[3] } else { hit[0] / oe[2] };
    let up = (hit[1] - yb[0]) / (yb[1] - yb[0]).max(0.01);
    along >= (span >> 12) as f32 / 4095.0 && along <= (span & 4095) as f32 / 4095.0
        && up >= (tall >> 12) as f32 / 4095.0 && up <= (tall & 4095) as f32 / 4095.0
}

/// `iv_lamp_shares`, mirrored: does `lamp` light a surface at `p`?
#[cfg(test)]
pub(crate) fn lamp_shares_space(all: &[InteriorVolume], p: [f32; 3], lamp: [f32; 3], practical: bool) -> bool {
    let at = |q| all.iter().find(|v| sealed_holds(v, q, 0.05));
    let same = |a: &InteriorVolume, b: &InteriorVolume| a.probe_box_min[..3] == b.probe_box_min[..3] && a.probe_box_max[..3] == b.probe_box_max[..3];
    let Some(room) = at(p) else {
        return !practical || at(lamp).is_none_or(|from| through_opening(from, lamp, p));
    };
    all.iter().any(|v| sealed_holds(v, lamp, 0.1) && (same(room, v) || sealed_holds(v, p, 0.05)))
        || (through_opening(room, p, lamp) && at(lamp).is_none_or(|from| through_opening(from, lamp, p)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    /// Two sealed 4 x 4 x 2.6 m rooms with a 0.6 m party wall: no lamp crosses a wall.
    #[test]
    fn a_lamp_lights_only_its_own_space_through_walls() {
        let room = |x: f32| InteriorVolume {
            origin_extent: [x, 0.0, 4.0, 4.0],
            inv_basis: [1.0, 0.0, 0.0, 1.0],
            y_bounds_flags: [0.0, 2.6, (IV_SEAL_SUN | IV_SEAL_SKY) as f32, 0.5],
            probe_box_min: [x, 0.0, 0.0, -1.0],
            ..bytemuck::Zeroable::zeroed()
        };
        let all = [room(0.0), room(4.6)];
        let floor = [2.0, 0.0, 2.0];
        let (street, own, porch) = ([2.0, 2.0, -2.0], [2.0, 2.5, 2.0], [2.0, 2.2, -0.15]);
        assert!(!lamp_shares_space(&all, floor, street, false), "a street lamp 2 m outside gives 0");
        assert!(!lamp_shares_space(&all, floor, porch, true), "nor a porch lamp");
        assert!(lamp_shares_space(&all, floor, own, true));
        assert!(!lamp_shares_space(&all, [4.6, 1.2, 2.0], own, true), "0 on the neighbour's wall");
        let pavement = [2.0, 0.0, -1.0];
        assert!(!lamp_shares_space(&all, pavement, own, true), "a room fitting stays in");
        assert!(lamp_shares_space(&all, pavement, porch, true));
        assert!(lamp_shares_space(&all, pavement, street, false));
        let shader = crate::wgsl!("sky_light.wgsl");
        assert!(shader.contains("!iv_lamp_shares(lamp_room, lamp_parts, lamp_air, li.pos,"));
    }

    /// The rooms' boxes are read after a lamp's cheap tests, and a surface asks for its room's parts
    /// once, not once a lamp: 30 boxes and 64 lamps a pixel took a station hall to 260 ms a frame.
    #[test]
    fn a_lamp_loop_reads_the_rooms_boxes_last_and_the_parts_once() {
        const { assert!(MAX_INTERIOR_VOLUMES <= 32) }; // a bit each
        let s = crate::wgsl!("sky_light.wgsl");
        let at = |t: &str| s.find(t).unwrap_or_else(|| panic!("{t}"));
        let gate = at("!iv_lamp_shares(lamp_room, lamp_parts,");
        assert!(at("if (d2_raw >= r_max * r_max) {") < gate && at("if (!is_neon && dot(n, d) <= 0.0) {") < gate);
        assert_eq!(s.matches("iv_room_parts(").count(), 1);
        let shader = crate::wgsl!("interior_volumes.wgsl");
        let body = shader.split("fn iv_lamp_shares(").nth(1).unwrap().split("\n}").next().unwrap();
        assert!(!body.contains("iv_count()") && !body.contains("iv_same_room("), "no walk over every box a lamp");
    }

    /// A wall on the edge of its room's box: rounding alone (a tenth of a millimetre) must not decide
    /// whose lamp lights a pixel. The air before the wall has one answer, the wall itself has two.
    #[test]
    fn a_wall_on_a_rooms_edge_has_one_answer_for_every_pixel() {
        let shader = crate::wgsl!("interior_volumes.wgsl");
        let step: f32 = shader.split("const IV_AIR_M: f32 = ").nth(1).unwrap().split(';').next().unwrap().parse().unwrap();
        assert!(crate::wgsl!("sky_light.wgsl").contains("let lamp_air = iv_air(world, n);"));
        let room = |x: f32| InteriorVolume {
            origin_extent: [x, 0.0, 4.0, 4.0],
            inv_basis: [1.0, 0.0, 0.0, 1.0],
            y_bounds_flags: [0.0, 2.6, (IV_SEAL_SUN | IV_SEAL_SKY) as f32, 0.5],
            probe_box_min: [x, 0.0, 0.0, -1.0],
            ..bytemuck::Zeroable::zeroed()
        };
        // two homes with a 0.1 m party wall: the second's side of it, and its outer wall's inner side
        let all = [room(0.0), room(4.1)];
        let (next, street) = ([2.0, 2.4, 2.0], [12.0, 6.0, 2.0]);
        let answers = |x: f32, n: f32, off: f32, lamp| {
            (-20..=20).map(|k| lamp_shares_space(&all, [x + k as f32 * 1e-4 + n * off, 1.2, 2.0], lamp, false)).collect::<Vec<_>>()
        };
        // the drawn wall stands up to the box's margin off the box
        for drawn in [-0.05f32, 0.0, 0.05] {
            assert!(answers(4.1 + drawn, 1.0, step, next).iter().all(|&lit| !lit), "party wall {drawn}");
            assert!(answers(8.1 + drawn, -1.0, step, street).iter().all(|&lit| !lit), "outer wall {drawn}");
        }
        let bare = answers(8.15, -1.0, 0.0, street);
        assert!(bare.contains(&true) && bare.contains(&false), "the fault, without the step");
    }

    #[test]
    fn interior_bounds_cover_rotated_rooms_and_fade_at_every_active_count() {
        let mut rooms = Vec::new();
        let mut points = Vec::new();
        for i in 0..MAX_INTERIOR_VOLUMES {
            let (sin, cos) = (i as f64 * 0.57).sin_cos();
            let a = [cos * 1.4, sin * 1.4];
            let b = [-sin + 0.3 * cos, cos + 0.3 * sin];
            let o = [1000. * (i % 4) as f64 - 3000., (i / 4) as f64 * 11.];
            let room = InteriorVolume::from_basis(o, a, b, [8., 6.], -11., -7., IV_SEAL_SUN | IV_SEAL_SKY)
                .unwrap().with_portal_fade(1.25);
            rooms.push(room);
            for x in [-0.35, 8.35] {
                for z in [-0.35, 6.35] {
                    for y in [-12.25, -6.85] {
                        points.push([(o[0] + x * a[0] + z * b[0]) as f32, y, (o[1] + x * a[1] + z * b[1]) as f32]);
                    }
                }
            }
            let r = interior_bounds(&rooms);
            let covered = |p: [f32; 3]| (0..4).any(|slot| (0..3).all(|j| r[2*j][slot] <= p[j] && p[j] <= r[2*j+1][slot]));
            assert!(points.iter().all(|&p| covered(p)), "lost a corner with {} rooms", rooms.len());
            assert!(!covered([1200., -10., 30.]));
        }
        rooms.last_mut().unwrap().inv_basis = [1., 1., 1., 1.];
        assert_eq!(interior_bounds(&rooms), [[0.; 4]; 6]);
    }

    #[test]
    fn interior_bounds_gpu_reject_the_gap_without_losing_the_second_room() {
        let rooms = [0., 100.].map(|x| InteriorVolume::from_basis(
            [x, 0.], [1., 0.], [0., 1.], [10., 8.], 2., 6., IV_SEAL_SKY,
        ).unwrap());
        let params = interior_bounds(&rooms).map(|[a, b, c, d]| format!("vec4f({a:?}, {b:?}, {c:?}, {d:?})")).join(", ");
        let src = format!(r#"{}
var<private> look: Look;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let x = f32(id.x) * 50. + 5.;
    let indoor = iv_possible(vec3f(x, 4., 3.), {params});
    let above = iv_possible(vec3f(x, 8., 3.), {params});
    let outside = iv_possible(vec3f(x, 4., -5.), {params});
    let z = vec4f(0.);
    let fallback = iv_possible(vec3f(x, 4., 3.), z, z, z, z, z, z);
    results[2u * id.x] = vec4f(vec4<bool>(indoor, above, outside, fallback));
}}"#, crate::look::look_common_source());
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 3, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(&row[..4], &[if i == 1 { 0. } else { 1. }, 0., 0., 1.]);
        }
    }

    #[test]
    fn wgsl_struct_matches_rust_128_byte_layout() {
        let src = format!(
            "{}\n@group(1) @binding(0) var<uniform> look: Look;\n@group(1) @binding(25) var<storage, read> lx_interiors: array<InteriorVolume>;\n{WGSL}",
            crate::look::look_common_source()
        );
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("InteriorVolume")).expect("InteriorVolume");
        let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("InteriorVolume struct") };
        assert_eq!(*span as usize, std::mem::size_of::<InteriorVolume>());
        assert_eq!(members.len(), 8);
        for (i, mem) in members.iter().enumerate() {
            assert_eq!(mem.offset as usize, i * 16, "field {i} offset");
        }
    }

    #[test]
    fn from_basis_maps_oriented_box_and_refuses_degenerate_inputs() {
        let theta = 45.0f64.to_radians();
        let u = [theta.cos(), -theta.sin()];
        let v = [theta.sin(), theta.cos()];
        let vol = InteriorVolume::from_basis([1950.0, -1620.0], u, v, [200.0, 27.0], -4.0, 0.2, IV_SEAL_SUN | IV_SEAL_SKY | IV_DEPTH_HAZE)
            .expect("valid station volume");
        let pt = [
            (1950.0 + u[0] * 100.0 + v[0] * 13.5) as f32,
            -2.0,
            (-1620.0 + u[1] * 100.0 + v[1] * 13.5) as f32,
        ];
        let [lx, lz] = vol.world_to_local([pt[0], pt[2]]);
        assert!((lx - 100.0).abs() < 1e-3 && (lz - 13.5).abs() < 1e-3, "({lx}, {lz})");
        assert!(vol.contains(pt));
        assert!((vol.eval_weight(pt) - 1.0).abs() < 1e-5);
        assert_eq!(vol.eval_seals(pt), (1.0, 1.0));
        // Outside vertically
        assert_eq!(vol.eval_weight([pt[0], 3.0, pt[2]]), 0.0);
        // Degenerate basis or zero extent refused
        assert!(InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 10.0], 0.0, 4.0, 0).is_none());
        assert!(InteriorVolume::from_basis([0.0, 0.0], u, v, [0.0, 10.0], 0.0, 4.0, 0).is_none());
        assert!(InteriorVolume::from_basis([0.0, 0.0], u, v, [10.0, 10.0], 4.0, 4.0, 0).is_none());
    }

    #[test]
    fn closed_station_box_keeps_full_seal_on_inner_side_walls_and_ceiling() {
        let vol = InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [27.0, 235.0], -3.4, 1.5, IV_SEAL_SUN | IV_SEAL_SKY | IV_MICRO_AO)
            .unwrap()
            .with_portal_fade(2.4);
        // Inner side walls (`lx = 0.0` and `lx = 27.0`) and ceiling slab (`ceil_y - 0.20`) stay fully sealed.
        assert!((vol.eval_weight([0.0, -1.0, 100.0]) - 1.0).abs() < 1e-5, "west inner wall");
        assert!((vol.eval_weight([27.0, -1.0, 100.0]) - 1.0).abs() < 1e-5, "east inner wall");
        assert!((vol.eval_weight([13.5, 1.30, 100.0]) - 1.0).abs() < 1e-5, "ceiling slab");
        assert_eq!(vol.eval_seals([0.0, -1.0, 100.0]), (1.0, 1.0));
        // Outside the 0.35 m concrete wall skin or street level above stays 0.0.
        assert_eq!(vol.eval_weight([-0.40, -1.0, 100.0]), 0.0, "outside wall skin");
        assert_eq!(vol.eval_weight([13.5, 1.80, 100.0]), 0.0, "above ceiling slab");
    }

    #[test]
    fn from_enclosure_preserves_bay_market_portal_and_bounds() {
        let theta = 37.0f64.to_radians();
        let across = [theta.cos(), theta.sin()];
        let back = [-theta.sin(), theta.cos()];
        let enc = InteriorEnclosure::from_basis([100.0, -200.0], across, back, 6.0, 10.5).unwrap();
        let vol = InteriorVolume::from_enclosure(enc);
        let at = |lx: f64, y: f32, lz: f64| {
            [
                (100.0 + across[0] * lx + back[0] * lz) as f32,
                y,
                (-200.0 + across[1] * lx + back[1] * lz) as f32,
            ]
        };
        let deep = vol.eval_weight(at(12.0, 8.0, 12.0));
        let doorway = vol.eval_weight(at(12.0, 8.0, 0.5));
        assert!((deep - 1.0).abs() < 1e-4, "deep inside market: {deep}");
        assert!(doorway > 0.30 && doorway < 0.75, "doorway daylight bleed: {doorway}");
        assert_eq!(vol.eval_weight(at(12.0, 12.0, 12.0)), 0.0, "above ceiling");
    }

    #[test]
    fn enclosed_light_portal_keeps_closed_surfaces_sealed() {
        let enclosure = InteriorEnclosure::from_basis([0.; 2], [1., 0.], [0., 1.], 0., 4.).unwrap();
        let v = InteriorVolume::from_enclosure(enclosure);
        let closed = v.with_portal(0., 0., 0, 0.);
        let shut = v.with_translucent_roof(1., 1.);
        assert_eq!(shut.for_lighting(true).portal_rect, closed.portal_rect);
        assert_eq!(shut.for_lighting(false).portal_rect, shut.portal_rect);
        for partial in [v.with_translucent_roof(0.99, 1.), v.with_translucent_roof(1., 0.99)] {
            assert_eq!(partial.for_lighting(true).portal_rect, partial.portal_rect);
        }
        for delta in [0., 0.008, 0.03] {
            for p in [[24. - delta, 2., 12.], [12., 2., 24. - delta], [12., 4. - delta, 12.]] {
                assert_eq!(v.weight_for(p, true), 1., "solid surface {p:?}");
                assert_eq!(closed.weight_for(p, true), 1., "closed box {p:?}");
                assert_eq!(shut.weight_for(p, true), 1., "closed skylight {p:?}");
            }
        }
        assert!(closed.weight_for([12., 4., 12.], false) < 0.81);
        assert_eq!(v.weight_for([12., 2., 24.], false), 0.);
        for p in [[0., 2., 12.], [12., 2., 0.], [24.1, 2., 12.], [12., 4.2, 12.]] {
            assert_eq!(v.weight_for(p, true), 0., "opening or outside {p:?}");
        }
        let front = [12., 2., 1.];
        assert_eq!(v.weight_for(front, false), v.weight_for(front, true));
    }

    #[test]
    fn enclosed_light_portal_transfer_and_authored_fill() {
        let enclosure = InteriorEnclosure::from_basis([0.; 2], [1., 0.], [0., 1.], 0., 4.).unwrap();
        let volume = InteriorVolume::from_enclosure(enclosure).with_ambient_floor([1.; 3], 0.2);
        // A smoothstep has value 1/2 at the midpoint. At these points the
        // solid box has unit weight, so a raw box incorrectly blocks all sky.
        let front = (0.12 + 3.8) * 0.5;
        let side = (0.12 + 3.8 * 0.72) * 0.5;
        let all_sides = volume.with_portal(10.6, 13.4, 15, 3.8);
        for p in [[12., 2., front], [12., 2., 24. - front], [side, 2., 12.], [24. - side, 2., 12.]] {
            let (sun, sky) = all_sides.eval_seals(p);
            assert!((sun - 0.675).abs() < 1e-5 && (sky - 0.675).abs() < 1e-5, "{p:?} sun={sun} sky={sky}");
            // Unit outdoor irradiance, upward normal (1.08), authored 0.2.
            let e = (1. - sky) + sky * volume.ambient_floor[3] * 1.08;
            assert!((e - 0.4708).abs() < 1e-5);
            let doubled = (1. - sky).powi(2) + sky * volume.ambient_floor[3] * 1.08;
            assert!(e - doubled > 0.21);
        }
        assert_eq!(volume.eval_seals([12., 2., 0.]), (0., 0.));
        assert_eq!(volume.eval_seals([12., 2., 12.]), (1., 1.));
        assert_eq!(volume.with_translucent_roof(0., 0.75).eval_seals([12., 2., 12.]), (0.75, 0.));
        assert!(volume.eval_weight([3., 2., front]) > volume.eval_weight([12., 2., front]));
    }

    #[test]
    fn enclosed_light_roof_sides_keep_walls_independent_of_opacity() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let room = InteriorVolume::from_basis([0.; 2], [1., 0.], [0., 1.], [10.; 2], 0., 4., IV_SEAL_SKY | IV_SEAL_SUN)
            .unwrap()
            .with_portal_fade(0.25);
        for enclosed_light in [false, true] {
            with_shader_features(ShaderFeatures { enclosed_light, ..ShaderFeatures::NONE }, || {
                for (sky, sun) in [(0., 0.), (0., 1.), (1., 0.), (0.99, 1.), (1., 0.99), (1., 1.)] {
                    let canopy = room.with_translucent_roof(sky, sun);
                    let skylight = room.with_skylight(sky, sun);
                    for mask in 0..=IV_SIDES {
                        let v = room.with_roof_sides(sky, sun, mask);
                        if mask == 0 {
                            assert_eq!(v.portal_rect, skylight.portal_rect);
                        }
                        if !enclosed_light {
                            assert_eq!(v.for_lighting(false).portal_rect, canopy.portal_rect);
                        }
                        for t in [0., 0.03, 0.125, 0.25] {
                            for (side, p) in [
                                (IV_PORTAL_FRONT, [5., 2., t]), (IV_PORTAL_BACK, [5., 2., 10. - t]),
                                (IV_PORTAL_LEFT, [t, 2., 5.]), (IV_PORTAL_RIGHT, [10. - t, 2., 5.]),
                            ] {
                                if !enclosed_light {
                                    assert_eq!(v.eval_seals(p), canopy.eval_seals(p));
                                    continue;
                                }
                                let u = t / 0.25;
                                let k = if mask & side == 0 { 1. } else { u * u * (3. - 2. * u) };
                                let (s, a) = v.eval_seals(p);
                                assert!((s - k * sun).abs() < 1e-5 && (a - k * sky).abs() < 1e-5,
                                    "sides={mask}, p={p:?}, sky={sky}, sun={sun}, got {a}, {s}");
                            }
                        }
                        if enclosed_light {
                            assert_eq!(v.eval_seals([5., 4., 5.]), (sun, sky));
                            assert_eq!(v.eval_seals([5., 2., -0.06]), (0., 0.));
                        }
                    }
                }
                let wall = [5., 2., 0.03];
                let legacy = room.with_translucent_roof(0.99, 1.);
                assert!(legacy.eval_seals(wall).1 < 0.04);
                if enclosed_light {
                    assert_eq!(room.with_skylight(0.99, 1.).eval_seals(wall), (1., 0.99));
                    // Roof coefficients also specify the active channels in a sky-only volume.
                    let mut sky_only = room.with_roof_sides(0.7, 0., IV_PORTAL_BACK);
                    sky_only.y_bounds_flags[2] = IV_SEAL_SKY as f32;
                    assert_eq!(sky_only.eval_seals(wall), (0., 0.7));
                }
            });
        }
    }

    #[test]
    fn enclosed_light_portal_shader_parity() {
        use crate::look::{ShaderFeatures, with_shader_features};
        // Check calls in the compiled graph. A shared helper present in the
        // preamble but bypassed by a hit shader must fail this test.
        let calls = |m: &naga::Module, from: &str, to: &str| {
            let (_, f) = m.functions.iter().find(|(_, f)| f.name.as_deref() == Some(from))
                .unwrap_or_else(|| panic!("missing {from}"));
            f.expressions.iter().any(|(_, e)| {
                matches!(e, naga::Expression::CallResult(h) if m.functions[*h].name.as_deref() == Some(to))
            })
        };
        for (enclosed_light, source_lighting) in [(false, false), (false, true), (true, false), (true, true)] {
            let f = ShaderFeatures {
                enclosed_light, source_lighting, supermarket: true, interior_pbr: true,
                interior_volumes: true, rt_gi: true, rt_reflect: true,
                ..ShaderFeatures::NONE
            };
            with_shader_features(f, || {
                for (label, src, eval, hit) in [
                    ("raster", crate::look::city_shader_source(), "iv_eval", "look_light"),
                    ("gi", crate::rt_gi::shader_source(), "rt_iv_eval", "rt_hit_light_ex"),
                    ("reflection", crate::rt_reflect::shader_source(), "rt_iv_eval", "rt_hit_light_ex"),
                ] {
                    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
                    assert!(calls(&m, hit, eval), "{label}: {hit} bypassed {eval}");
                    assert_eq!(calls(&m, eval, "iv_box_weight"), label == "raster" || enclosed_light, "{label}");
                    if enclosed_light {
                        assert!(calls(&m, eval, "iv_portal_box") && calls(&m, "iv_box_weight", "iv_portal_box"),
                            "{label} bypassed side-aware culling or transfer");
                    }
                    assert_eq!(calls(&m, hit, "iv_fallback_seal"), enclosed_light, "{label}");
                }
            });
        }
    }

    #[test]
    fn translucent_roof_filters_sky_while_preserving_sunlight() {
        let vol = InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [40.0, 20.0], 0.0, 12.0, IV_SEAL_SKY | IV_DEPTH_HAZE | IV_MICRO_AO)
            .unwrap()
            .with_translucent_roof(0.35, 0.0)
            .with_haze([0.85, 0.90, 0.84], 0.008);
        let (sun_s, sky_s) = vol.eval_seals([20.0, 4.0, 10.0]);
        assert_eq!(sun_s, 0.0, "Conservatory lets direct sunlight in");
        assert!((sky_s - 0.35).abs() < 1e-5, "Conservatory filters sky to 35%");
    }

    #[test]
    fn shader_gates_and_naga_validate_across_interior_volume_permutations() {
        use crate::look::{
            ao_shader_source, city_shader_source, city_shader_source_blend, city_shader_source_blend_rt,
            city_shader_source_class, city_shader_source_far, city_shader_source_probe,
            city_shader_source_variant_probes, props_city_source, sf_select, with_shader_features,
            LookOptions, ShaderFeatures, ShadowLevels, AAA_ALL, CITY_GENERAL, CITY_LANDMARK,
            CITY_SPECIAL, CITY_STREET,
        };

        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };

        let gather = || -> String {
            format!(
                "{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}",
                crate::wgsl!("sky_common.wgsl"),
                crate::sky::sea_wgsl(),
                crate::shop_lights::wgsl()
                    + &crate::sky::cine_lamps_wgsl(crate::look::shader_features().cinematic)
                    + &crate::sky::night_photometry_wgsl()
                    + &crate::sky::lamp_bounce_wgsl()
                    + &crate::sky::lamp_units_wgsl(),
                sf_select(crate::wgsl!("sky_lights.wgsl"))
            )
        };

        // 1. Default LookOptions & ShaderFeatures::ALL / NONE keep interior_volumes off.
        let o = LookOptions::default();
        assert!(!o.interior_volumes);
        assert!(!ShaderFeatures::ALL.interior_volumes && !ShaderFeatures::NONE.interior_volumes);
        assert!(!ShaderFeatures::ALL.interior_volumes_active() && !ShaderFeatures::NONE.interior_volumes_active());
        assert!(ShaderFeatures::of(&LookOptions { interior_volumes: true, ..o }, false, false, false).interior_volumes);
        assert!(!ShaderFeatures::NONE.limit(&LookOptions { interior_volumes: true, ..o }).interior_volumes);
        assert!(ShaderFeatures { station: true, ..ShaderFeatures::NONE }.limit(&LookOptions { interior_volumes: true, ..o }).interior_volumes);

        // 2. When off (ShaderFeatures::ALL), zero multi-volume code leaks into any shader.
        with_shader_features(ShaderFeatures::ALL, || {
            for (label, src) in [
                ("city", city_shader_source()),
                ("occlusion", ao_shader_source()),
                ("gather", gather()),
                ("rt-gi", crate::rt_gi::shader_source()),
                ("rt-reflect", crate::rt_reflect::shader_source()),
                ("rt-composite", crate::rt_composite::shader_source()),
            ] {
                assert!(!src.contains("fn iv_eval"), "{label}: iv_eval leaked when off");
                assert!(!src.contains("iv_deck_sky"), "{label}: iv_deck_sky leaked when off");
                assert!(!src.contains("fn pg_box_parallax"), "{label}: pg_box_parallax leaked when off");
                assert!(!src.contains("fn ao_iv_micro_inside"), "{label}: ao_iv_micro_inside leaked when off");
                assert!(!src.contains("fn rt_iv_eval"), "{label}: rt_iv_eval leaked when off");
                assert!(!src.contains("// sf:INTERIOR_VOLUMES"), "{label}: unresolved marker");
            }
        });

        // 3. When enabled across medium, station, patina, and full hyper+RT permutations, every shader validates.
        let cases = [
            ("medium+iv", ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE }),
            ("station+iv", ShaderFeatures { interior_volumes: true, station: true, escalators: true, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL }),
            (
                "station+patina+cine+iv",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    escalators: true,
                    station_patina: true,
                    cinematic_shaders: true,
                    aaa_buildings: AAA_ALL,
                    ..ShaderFeatures::ALL
                },
            ),
            (
                "full-rt+market+station+iv",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    station_patina: true,
                    cinematic_shaders: true,
                    supermarket: true,
                    interior_pbr: true,
                    aaa_buildings: AAA_ALL,
                    rt_gi: true,
                    rt_reflect: true,
                    glass_rt: true,
                    rt_shadows: true,
                    rt_refine: true,
                    unified_reflect: true,
                    ..ShaderFeatures::ALL
                },
            ),
        ];
        for (name, f) in cases {
            with_shader_features(f, || {
                let srcs = [
                    ("city", city_shader_source(), true),
                    ("city general", city_shader_source_class(CITY_GENERAL), true),
                    ("city street", city_shader_source_class(CITY_STREET), true),
                    ("city landmark", city_shader_source_class(CITY_LANDMARK), true),
                    ("city special", city_shader_source_class(CITY_SPECIAL), true),
                    ("city probe", city_shader_source_probe(), true),
                    ("city blend", city_shader_source_blend(), true),
                    ("far", city_shader_source_far(), false),
                    ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)), false),
                ];
                for (label, src, expect_iv) in srcs {
                    validate(&format!("{name}/{label}"), &src);
                    assert_eq!(src.contains("fn iv_eval"), expect_iv, "{name}/{label}: iv_eval");
                    assert_eq!(src.contains("iv_deck_sky"), expect_iv, "{name}/{label}: iv_deck_sky");
                    assert_eq!(src.contains("fn pg_box_parallax"), expect_iv, "{name}/{label}: pg_box_parallax");
                    assert!(!src.contains("// sf:INTERIOR_VOLUMES"), "{name}/{label}: unresolved marker");
                }
                let ao_src = ao_shader_source();
                validate(&format!("{name}/occlusion"), &ao_src);
                assert!(ao_src.contains("fn ao_iv_micro_inside") && ao_src.contains("look.lx[21].w < 0.5"));

                let gather_src = gather();
                validate(&format!("{name}/gather"), &gather_src);
                assert!(gather_src.contains("SHOP_INT_SHADOW_FLAG") && gather_src.contains("INTERIOR_SHADOW_LIGHT_KIND"));

                let ls_src = crate::light_shadow::compute_source();
                validate(&format!("{name}/light_shadow"), &ls_src);
                assert!(ls_src.contains("LS_INTERIOR_SHADOW_KIND"));

                if f.rt_gi || f.rt_reflect || f.glass_rt {
                    for (label, src) in [
                        ("rt-gi", crate::rt_gi::shader_source()),
                        ("rt-reflect", crate::rt_reflect::shader_source()),
                        ("rt-composite", crate::rt_composite::shader_source()),
                    ] {
                        validate(&format!("{name}/{label}"), &src);
                        assert!(!src.contains("// sf:INTERIOR_VOLUMES"), "{name}/{label}: unresolved marker");
                    }
                    let blend_rt_frag = crate::rt_scene::blend_trace_wgsl(2);
                    assert!(!blend_rt_frag.contains("@binding(18)"), "{name}: blend-rt must strip binding 18 for Metal buffer cap");
                    assert!(blend_rt_frag.contains("return lx_interiors[i];"), "{name}: blend-rt must route interior fetch to Group 1");
                    let blend_rt_full = city_shader_source_blend_rt(&blend_rt_frag);
                    validate(&format!("{name}/city-blend-rt"), &blend_rt_full);
                }
            });
        }
    }
}
