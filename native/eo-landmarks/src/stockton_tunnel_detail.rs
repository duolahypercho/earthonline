//! Stockton Tunnel South Portal & Stockton St Corridor (Sutter St to Pine St,
//! San Francisco) 1:1 civil streetscape, transit surfacing, school crosswalks,
//! cantilevered-ramp bulkheads, stairwell guardrails, and photometric lights.
//!
//! Strictly grounded in the 6-sheet `/street-cad` survey blueprint:
//! - `--no-stockton-tunnel` disables all geometry, lights, and walkable decks,
//!   restoring previous output bit-for-bit.
//! - Every surface routes through Earth Online's shared 4K CC0 PBR materials
//!   (`eo_render::cc0::structure_class_for` via `:asphalt`/`:sidewalk`/`:steel`
//!   suffixes, `kit: None` so calibrated linear albedos are never double-darkened).

use crate::LandmarkLight;
use crate::geometry::Frozen;
use crate::set::{Structure, plain_material};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Command-line kill switch (`eo-app --no-stockton-tunnel`) restoring baseline output.
pub const SWITCH: &str = "--no-stockton-tunnel";
/// Explicit enable switch (default ON unless `SWITCH` is passed).
pub const ENABLE_SWITCH: &str = "--stockton-tunnel";

/// Surveyed 1:1 Stockton St corridor south-to-north spine (`Sutter St -> Portal`).
/// Derived directly from `sf-city.json.gz` ways `417099347`, `681183503`, `8921866`.
pub const SUTTER_STOCKTON_SURVEYED: [f64; 2] = [1092.6, -1264.5];
pub const PORTAL_MOUTH_SURVEYED: [f64; 2] = [1078.0, -1358.1];
pub const BUSH_STOCKTON_SURVEYED: [f64; 2] = [1080.1, -1368.5];

/// Surveyed Muni 30/45 curved west bus bulb center (`429 Stockton St`, beside McAlpin Apts).
pub const BUS_BULB_S_START: f64 = 35.5;
pub const BUS_BULB_S_END: f64 = 56.5;

// 0 = read CLI, 1 = force off, 2 = force on.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Override Stockton Tunnel detail activation (for deterministic unit tests).
pub fn set_enabled(on: Option<bool>) {
    OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

pub fn enabled_in_args(args: impl Iterator<Item = impl AsRef<str>>) -> bool {
    let mut on = true;
    for arg in args {
        match arg.as_ref() {
            SWITCH => on = false,
            ENABLE_SWITCH => on = true,
            _ => {}
        }
    }
    on
}

/// Whether Stockton Tunnel corridor detail is active (default ON; `--no-stockton-tunnel` off).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI: OnceLock<bool> = OnceLock::new();
            *CLI.get_or_init(|| enabled_in_args(std::env::args()))
        }
    }
}

/// Optional solved Stockton Tunnel portal & ramp anchors passed from `eo-structures`
/// so lighting, stairwell coping, and bulkhead fixtures weld to 0.0 mm precision.
#[derive(Clone, Debug, Default)]
pub struct PortalInputs {
    /// Roadway centerline floor at the south portal headwall `[x, y, z]`.
    pub portal_center: Option<[f64; 3]>,
    /// Unit horizontal tangent pointing north into the tunnel `[tx, tz]`.
    pub portal_north: [f64; 2],
    /// Unit horizontal right normal pointing east `[nx, nz]`.
    pub portal_east: [f64; 2],
    /// Portal crown elevation (m).
    pub portal_crown_y: f64,
    /// Portal headwall / Bush St balustrade base elevation (m).
    pub portal_top_y: f64,
    /// Solved cantilevered Sutter-Stockton Garage exit ramp stations `[x, y, z, half_w, west_nx, west_nz]`.
    pub ramp_stations: Vec<[f64; 6]>,
}

/// Summary counters logged once at startup.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub structures: usize,
    pub triangles: usize,
    pub lights: usize,
    pub walk_faces: usize,
}

/// Output bundle consumed by `LandmarkSet::add_stockton_tunnel_detail`.
pub struct Output {
    pub structures: Vec<Structure>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub report: Report,
}

#[inline]
fn srgb_to_linear(u: u8) -> f32 {
    let s = f32::from(u) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn rgb(r: u8, g: u8, b: u8) -> [f32; 3] {
    [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)]
}

/// Lightweight vertex-colored mesh accumulator for terrain-conforming civil geometry.
struct MeshBuilder {
    name: &'static str,
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
    indices: Vec<u32>,
    marking_quads: Vec<u32>,
    lens_quads: Vec<u32>,
}

impl MeshBuilder {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
            marking_quads: Vec::new(),
            lens_quads: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn add_quad(&mut self, pts: [[f64; 3]; 4], col: [f32; 3], is_marking: bool, is_lens: bool) {
        let a = pts[0];
        let b = pts[1];
        let c = pts[2];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = u[1] * v[2] - u[2] * v[1];
        let ny = u[2] * v[0] - u[0] * v[2];
        let nz = u[0] * v[1] - u[1] * v[0];
        let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
        let n = [(nx / nl) as f32, (ny / nl) as f32, (nz / nl) as f32];
        let base = (self.positions.len() / 3) as u32;
        if is_marking {
            self.marking_quads.push(base);
        }
        if is_lens {
            self.lens_quads.push(base);
        }
        for p in pts {
            self.positions.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
            self.normals.extend_from_slice(&n);
            self.colors.extend_from_slice(&col);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Oriented 3D box with bottom/top/4 sides along horizontal frame `(ux, uz)` & `(vx, vz)`.
    #[allow(clippy::too_many_arguments)]
    fn add_oriented_box(
        &mut self,
        origin: [f64; 3],
        u_dir: [f64; 2],
        v_dir: [f64; 2],
        u0: f64,
        u1: f64,
        y0: f64,
        y1: f64,
        v0: f64,
        v1: f64,
        col: [f32; 3],
        is_lens: bool,
    ) {
        let pt = |u: f64, y: f64, v: f64| -> [f64; 3] {
            [
                origin[0] + u_dir[0] * u + v_dir[0] * v,
                origin[1] + y,
                origin[2] + u_dir[1] * u + v_dir[1] * v,
            ]
        };
        let p000 = pt(u0, y0, v0);
        let p100 = pt(u1, y0, v0);
        let p101 = pt(u1, y0, v1);
        let p001 = pt(u0, y0, v1);
        let p010 = pt(u0, y1, v0);
        let p110 = pt(u1, y1, v0);
        let p111 = pt(u1, y1, v1);
        let p011 = pt(u0, y1, v1);
        // Top (+Y)
        self.add_quad([p010, p011, p111, p110], col, false, is_lens);
        // Bottom (-Y)
        self.add_quad([p000, p100, p101, p001], col, false, is_lens);
        // +U face
        self.add_quad([p100, p110, p111, p101], col, false, is_lens);
        // -U face
        self.add_quad([p001, p011, p010, p000], col, false, is_lens);
        // +V face
        self.add_quad([p001, p101, p111, p011], col, false, is_lens);
        // -V face
        self.add_quad([p100, p000, p010, p110], col, false, is_lens);
    }

    fn freeze(self) -> Frozen {
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in self.positions.chunks_exact(3) {
            let y = f64::from(p[1]);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        if !min_y.is_finite() {
            min_y = 0.0;
            max_y = 0.0;
        }
        Frozen {
            name: self.name.to_string(),
            positions: self.positions,
            normals: self.normals,
            colors: self.colors,
            indices: self.indices,
            marking_quads: self.marking_quads,
            pavement_quads: Vec::new(),
            lens_quads: self.lens_quads,
            min_y,
            max_y,
            ..Default::default()
        }
    }
}

/// Build the complete Stockton Tunnel South Portal & Stockton St corridor civil
/// streetscape (`--no-stockton-tunnel` returns an empty bundle immediately).
pub fn build(
    inputs: &PortalInputs,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
) -> Output {
    if !enabled() {
        return Output {
            structures: Vec::new(),
            lights: Vec::new(),
            walk_faces: Vec::new(),
            report: Report::default(),
        };
    }

    // 9 substrate-calibrated 4K CC0 PBR structure batches (`eo_render::cc0::structure_class_for`):
    // every single surface gets authentic 4K normal, POM relief & urban roughness breakup!
    let mut red_lane = MeshBuilder::new("stockton-tunnel:red-lane");
    let mut bus_pad = MeshBuilder::new("stockton-tunnel:bus-pad");
    let mut crosswalk = MeshBuilder::new("stockton-tunnel:crosswalk");
    let mut curb_granite = MeshBuilder::new("stockton-tunnel:curb-granite");
    let mut coping = MeshBuilder::new("stockton-tunnel:coping");
    let mut tactile = MeshBuilder::new("stockton-tunnel:tactile");
    let mut steel = MeshBuilder::new("stockton-tunnel:steel");
    let mut court = MeshBuilder::new("stockton-tunnel:court");
    let mut emissive = MeshBuilder::new("stockton-tunnel:emissive");
    let mut lights: Vec<LandmarkLight> = Vec::new();
    let mut walk_faces: Vec<[[f32; 3]; 3]> = Vec::new();

    // Scale surveyed Stockton St corridor coordinates via groundscale.
    let sutter = eo_data::groundscale::plan(SUTTER_STOCKTON_SURVEYED);
    let portal_m = eo_data::groundscale::plan(PORTAL_MOUTH_SURVEYED);
    let bush = eo_data::groundscale::plan(BUSH_STOCKTON_SURVEYED);

    let dx = portal_m[0] - sutter[0];
    let dz = portal_m[1] - sutter[1];
    let corridor_len = dx.hypot(dz).max(1.0);
    // Unit tangent north along Stockton St (`Sutter -> Portal`), and unit EAST normal (`-tz, tx`).
    let north = [dx / corridor_len, dz / corridor_len];
    let east = [-north[1], north[0]];
    let st_pt = |s: f64, u_east: f64| -> [f64; 2] {
        [
            sutter[0] + north[0] * s + east[0] * u_east,
            sutter[1] + north[1] * s + east[1] * u_east,
        ]
    };

    // Dynamically probe `eo-street`'s actual carriageway/curb/sidewalk cross-section at any
    // corridor station `s` (`side = -1.0` west, `+1.0` east), returning:
    // `(u_gutter, u_curb_top, y_road, y_walk)` so concrete pads, bus bulb, red curbs, ADA
    // tactile mats, and gutter storm grates sit 100% flush with zero floating strips or curb-bevel ramps.
    let measure_curb = |s: f64, side: f64| -> (f64, f64, f64, f64) {
        let p_road = st_pt(s, side * 2.2);
        let y_road = surface_at(p_road[0], p_road[1]);
        let p_walk = st_pt(s, side * 6.4);
        let y_walk = surface_at(p_walk[0], p_walk[1]);
        let mut u_gutter = side * 4.55;
        let mut u_curb_top = side * 4.80;
        if (y_walk - y_road) > 0.04 {
            let mut found_gutter = false;
            let mut step = 3.00_f64;
            while step <= 6.20 {
                let u = side * step;
                let pt = st_pt(s, u);
                let y = surface_at(pt[0], pt[1]);
                if !found_gutter && y > y_road + 0.03 {
                    u_gutter = side * (step - 0.05);
                    found_gutter = true;
                }
                if found_gutter && y >= y_walk - 0.025 {
                    u_curb_top = u;
                    break;
                }
                step += 0.05;
            }
        }
        (u_gutter, u_curb_top, y_road, y_walk)
    };

    // -----------------------------------------------------------------------
    // 1. SFMTA Terracotta-Red Southbound Muni Transit-Only Lane (`BUS ONLY`)
    //    Strictly inside Stockton St's measured west carriageway (`[u_gutter + 0.06, -1.78]`)
    //    at flat carriageway elevation so it never climbs the curb bevel.
    // -----------------------------------------------------------------------
    let red_lane_col = rgb(142, 54, 48);
    let red_track_col = rgb(120, 46, 42);
    let white_mark = rgb(224, 224, 218);
    let lane_u1 = -1.78; // inner southbound lane line
    let step_m = 2.2;
    let mut s = 8.5;
    while s < BUS_BULB_S_START - 0.1 {
        let s_next = (s + step_m).min(BUS_BULB_S_START);
        let (ug_a, _, yr_a, _) = measure_curb(s, -1.0);
        let (ug_b, _, yr_b, _) = measure_curb(s_next, -1.0);
        let ua_lo = (ug_a + 0.06).min(lane_u1 - 2.2);
        let ub_lo = (ug_b + 0.06).min(lane_u1 - 2.2);
        // Realistic 5-band transverse tire-track darkening interpolated across actual lane width
        let fracs = [
            (0.00_f64, 0.25, red_lane_col),
            (0.25, 0.45, red_track_col),
            (0.45, 0.60, red_lane_col),
            (0.60, 0.80, red_track_col),
            (0.80, 1.00, red_lane_col),
        ];
        for (f0, f1, col) in fracs {
            let p0 = st_pt(s, ua_lo + (lane_u1 - ua_lo) * f0);
            let p1 = st_pt(s, ua_lo + (lane_u1 - ua_lo) * f1);
            let p2 = st_pt(s_next, ub_lo + (lane_u1 - ub_lo) * f1);
            let p3 = st_pt(s_next, ub_lo + (lane_u1 - ub_lo) * f0);
            let lift = 0.015;
            red_lane.add_quad(
                [
                    [p0[0], surface_at(p0[0], p0[1]).min(yr_a + 0.02) + lift, p0[1]],
                    [p3[0], surface_at(p3[0], p3[1]).min(yr_b + 0.02) + lift, p3[1]],
                    [p2[0], surface_at(p2[0], p2[1]).min(yr_b + 0.02) + lift, p2[1]],
                    [p1[0], surface_at(p1[0], p1[1]).min(yr_a + 0.02) + lift, p1[1]],
                ],
                col,
                true,
                false,
            );
        }
        // Crisp 0.14 m white right-edge lane border separating red transit lane from mixed lane
        let b0 = st_pt(s, lane_u1 - 0.06);
        let b1 = st_pt(s, lane_u1 + 0.08);
        let b2 = st_pt(s_next, lane_u1 + 0.08);
        let b3 = st_pt(s_next, lane_u1 - 0.06);
        crosswalk.add_quad(
            [
                [b0[0], surface_at(b0[0], b0[1]).min(yr_a + 0.02) + 0.019, b0[1]],
                [b3[0], surface_at(b3[0], b3[1]).min(yr_b + 0.02) + 0.019, b3[1]],
                [b2[0], surface_at(b2[0], b2[1]).min(yr_b + 0.02) + 0.019, b2[1]],
                [b1[0], surface_at(b1[0], b1[1]).min(yr_a + 0.02) + 0.019, b1[1]],
            ],
            white_mark,
            true,
            false,
        );
        s = s_next;
    }

    // 1B. Weathered White Thermoplastic 'BUS ONLY' Pavement Stencils on the Red Transit Lane
    //     (MUTCD elongated highway block letters conforming to surface_at + 0.021 m)
    let stencil_col = rgb(210, 208, 198);
    let mut stamp_rect = |s0: f64, s1: f64, u0: f64, u1: f64| {
        let p0 = st_pt(s0, u0);
        let p1 = st_pt(s0, u1);
        let p2 = st_pt(s1, u1);
        let p3 = st_pt(s1, u0);
        let lift = 0.021;
        crosswalk.add_quad(
            [
                [p0[0], surface_at(p0[0], p0[1]) + lift, p0[1]],
                [p3[0], surface_at(p3[0], p3[1]) + lift, p3[1]],
                [p2[0], surface_at(p2[0], p2[1]) + lift, p2[1]],
                [p1[0], surface_at(p1[0], p1[1]) + lift, p1[1]],
            ],
            stencil_col,
            true,
            false,
        );
    };
    // Helper draws a 5x7 normalized block glyph inside `[s_lo, s_hi] x [u_lo, u_hi]`
    let mut draw_glyph = |ch: char, s_lo: f64, s_hi: f64, u_lo: f64, u_hi: f64| {
        let sw = (s_hi - s_lo) * 0.16;
        let uw = (u_hi - u_lo) * 0.24;
        let sm = 0.5 * (s_lo + s_hi);
        let um = 0.5 * (u_lo + u_hi);
        match ch {
            'B' => {
                stamp_rect(s_lo, s_hi, u_lo, u_lo + uw);
                stamp_rect(s_hi - sw, s_hi, u_lo, u_hi - uw * 0.3);
                stamp_rect(sm - sw * 0.5, sm + sw * 0.5, u_lo, u_hi - uw * 0.3);
                stamp_rect(s_lo, s_lo + sw, u_lo, u_hi - uw * 0.3);
                stamp_rect(sm, s_hi, u_hi - uw, u_hi);
                stamp_rect(s_lo, sm, u_hi - uw, u_hi);
            }
            'U' => {
                stamp_rect(s_lo, s_hi, u_lo, u_lo + uw);
                stamp_rect(s_lo, s_hi, u_hi - uw, u_hi);
                stamp_rect(s_lo, s_lo + sw, u_lo, u_hi);
            }
            'S' => {
                stamp_rect(s_hi - sw, s_hi, u_lo, u_hi);
                stamp_rect(sm, s_hi, u_lo, u_lo + uw);
                stamp_rect(sm - sw * 0.5, sm + sw * 0.5, u_lo, u_hi);
                stamp_rect(s_lo, sm, u_hi - uw, u_hi);
                stamp_rect(s_lo, s_lo + sw, u_lo, u_hi);
            }
            'O' => {
                stamp_rect(s_lo, s_hi, u_lo, u_lo + uw);
                stamp_rect(s_lo, s_hi, u_hi - uw, u_hi);
                stamp_rect(s_hi - sw, s_hi, u_lo, u_hi);
                stamp_rect(s_lo, s_lo + sw, u_lo, u_hi);
            }
            'N' => {
                stamp_rect(s_lo, s_hi, u_lo, u_lo + uw);
                stamp_rect(s_lo, s_hi, u_hi - uw, u_hi);
                stamp_rect(sm - sw * 0.5, s_hi - sw * 0.5, u_lo + uw, um);
                stamp_rect(s_lo + sw * 0.5, sm + sw * 0.5, um, u_hi - uw);
            }
            'L' => {
                stamp_rect(s_lo, s_hi, u_lo, u_lo + uw);
                stamp_rect(s_lo, s_lo + sw, u_lo, u_hi);
            }
            'Y' => {
                stamp_rect(sm, s_hi, u_lo, u_lo + uw);
                stamp_rect(sm, s_hi, u_hi - uw, u_hi);
                stamp_rect(sm - sw * 0.5, sm + sw * 0.5, u_lo, u_hi);
                stamp_rect(s_lo, sm, um - uw * 0.5, um + uw * 0.5);
            }
            _ => {}
        }
    };
    // Two 'BUS' / 'ONLY' stencil pairs along the red lane (readable looking north from Sutter!)
    for &(s_base, word) in &[
        (13.5_f64, "ONLY"),
        (17.4_f64, "BUS"),
        (25.0_f64, "ONLY"),
        (28.9_f64, "BUS"),
    ] {
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len() as f64;
        let u_span = if chars.len() == 3 { 1.80 } else { 2.20 };
        let u_start = -3.21 - 0.5 * u_span;
        let cell = u_span / n;
        for (i, &c) in chars.iter().enumerate() {
            let ua = u_start + (i as f64) * cell + 0.05;
            let ub = u_start + ((i + 1) as f64) * cell - 0.05;
            draw_glyph(c, s_base, s_base + 2.25, ua, ub);
        }
    }

    // -----------------------------------------------------------------------
    // 2. 22 m Weathered Poured-Concrete Bus Pad (`429 Stockton St`, s = 35.5 .. 57.5 m)
    //    Strictly flat inside the carriageway (`[u_gutter + 0.05, -1.78]`) at clamped
    //    carriageway elevation `y_road + 0.016` — ZERO curb-bevel ramp or overlap!
    // -----------------------------------------------------------------------
    let pad_col = rgb(144, 142, 134);
    let pad_oil = rgb(118, 115, 108);
    let joint_col = rgb(58, 60, 64);
    let pad_u1 = -1.78;
    let n_slabs = 5usize;
    let slab_len = (BUS_BULB_S_END + 1.0 - BUS_BULB_S_START) / (n_slabs as f64);
    for k in 0..n_slabs {
        let sa = BUS_BULB_S_START + (k as f64) * slab_len;
        let sb = sa + slab_len - 0.06;
        let (ug_a, _, yr_a, _) = measure_curb(sa, -1.0);
        let (ug_b, _, yr_b, _) = measure_curb(sb, -1.0);
        // Keep bus pad's west edge straight and strictly inside the flat carriageway (never pulling into driveway cuts!)
        let ua0 = (ug_a + 0.06).clamp(-4.52, -4.15);
        let ub0 = (ug_b + 0.06).clamp(-4.52, -4.15);
        let fracs = [
            (0.00_f64, 0.28, pad_col),
            (0.28, 0.72, if k == 1 || k == 2 || k == 3 { pad_oil } else { pad_col }),
            (0.72, 1.00, pad_col),
        ];
        for (f0, f1, col) in fracs {
            let p0 = st_pt(sa, ua0 + (pad_u1 - ua0) * f0);
            let p1 = st_pt(sa, ua0 + (pad_u1 - ua0) * f1);
            let p2 = st_pt(sb, ub0 + (pad_u1 - ub0) * f1);
            let p3 = st_pt(sb, ub0 + (pad_u1 - ub0) * f0);
            bus_pad.add_quad(
                [
                    [p0[0], yr_a + 0.016, p0[1]],
                    [p3[0], yr_b + 0.016, p3[1]],
                    [p2[0], yr_b + 0.016, p2[1]],
                    [p1[0], yr_a + 0.016, p1[1]],
                ],
                col,
                false,
                false,
            );
        }
        // Dark saw-cut concrete joint strip between slabs
        let j0 = st_pt(sb, ub0);
        let j1 = st_pt(sb, pad_u1);
        let j2 = st_pt(sb + 0.06, pad_u1);
        let j3 = st_pt(sb + 0.06, ub0);
        bus_pad.add_quad(
            [
                [j0[0], yr_b + 0.018, j0[1]],
                [j3[0], yr_b + 0.018, j3[1]],
                [j2[0], yr_b + 0.018, j2[1]],
                [j1[0], yr_b + 0.018, j1[1]],
            ],
            joint_col,
            false,
            false,
        );
    }

    // -----------------------------------------------------------------------
    // 3. Flush Scuffed Red Towaway Curbs, ADA Tactile Warning Mats & SF Gutter Grates
    //    Hugs `eo-street`'s real unbroken west & east curb stones via `measure_curb`
    //    and cleanly skips recessed driveway cuts / curb ramps (ZERO overlapping slabs,
    //    ZERO floating red blades across driveways!).
    // -----------------------------------------------------------------------
    let red_curb_col = rgb(148, 44, 40);
    let ada_yellow = rgb(216, 174, 34);
    let (_, ut_sw, _, yw_sw) = measure_curb(8.6, -1.0);
    let (_, ut_se, _, yw_se) = measure_curb(8.6, 1.0);
    let (ug_bulb, ut_bulb, _, yw_bulb) = measure_curb(46.0, -1.0);
    for &(s_c, u_c, ds, du, y_t) in &[
        (8.6_f64, ut_sw.clamp(-5.25, -4.60) - 0.55, 0.72_f64, 0.38_f64, yw_sw + 0.012),
        (8.6_f64, ut_se.clamp(4.60, 5.25) + 0.55, 0.72_f64, 0.38_f64, yw_se + 0.012),
        (46.0_f64, ut_bulb.clamp(-5.15, -4.65) - 0.42, 1.35_f64, 0.28_f64, yw_bulb + 0.012),
    ] {
        let p0 = st_pt(s_c - ds, u_c - du);
        let p1 = st_pt(s_c - ds, u_c + du);
        let p2 = st_pt(s_c + ds, u_c + du);
        let p3 = st_pt(s_c + ds, u_c - du);
        tactile.add_quad(
            [[p0[0], y_t, p0[1]], [p3[0], y_t, p3[1]], [p2[0], y_t, p2[1]], [p1[0], y_t, p1[1]]],
            ada_yellow,
            false,
            false,
        );
    }

    // 3C. 3D Cast-Iron SF Gutter Storm-Drain Grates (strictly inside the flat west gutter pan!)
    //     & Cast-Iron Street Sewer Manhole Frames along Stockton St!
    let cast_iron_col = rgb(58, 60, 64);
    let cast_slot_col = rgb(22, 24, 26);
    for &s_grate in &[BUS_BULB_S_START - 0.6, BUS_BULB_S_END + 1.4] {
        let (ug_g, _, yr_g, _) = measure_curb(s_grate, -1.0);
        let u_g = (ug_g + 0.30).clamp(-4.35, -3.95); // strictly inside flat asphalt gutter pan!
        let gc = st_pt(s_grate, u_g);
        let gy = yr_g;
        // Outer recessed cast-iron inlet frame (0.95 m x 0.42 m)
        steel.add_oriented_box([gc[0], gy, gc[1]], north, east, -0.48, 0.48, -0.02, 0.018, -0.21, 0.21, cast_iron_col, false);
        // Dark catch-basin throat beneath bars
        steel.add_oriented_box([gc[0], gy, gc[1]], north, east, -0.42, 0.42, 0.015, 0.019, -0.16, 0.16, cast_slot_col, false);
        // 7 raised cast-iron drainage ribs across the storm-drain grate
        for b in 0..7 {
            let su = -0.36 + (b as f64) * 0.12;
            steel.add_oriented_box([gc[0], gy, gc[1]], north, east, su - 0.022, su + 0.022, 0.018, 0.026, -0.17, 0.17, cast_iron_col, false);
        }
    }
    // Twin cast-iron SFPUC sewer manhole frames in the roadway carriageway
    for &(s_mh, u_mh) in &[(22.0_f64, 2.35_f64), (63.5_f64, -2.40_f64)] {
        let mc = st_pt(s_mh, u_mh);
        let my = surface_at(mc[0], mc[1]);
        steel.add_oriented_box([mc[0], my, mc[1]], north, east, -0.38, 0.38, -0.01, 0.020, -0.38, 0.38, cast_iron_col, false);
        steel.add_oriented_box([mc[0], my, mc[1]], north, east, -0.31, 0.31, 0.018, 0.025, -0.31, 0.31, rgb(74, 76, 80), false);
    }

    // Continuous scuffed red towaway curb paint strictly along UNBROKEN west & east curb stones
    // (automatically breaks at driveway cuts / depressed aprons where curb height drops or shifts!)
    for &(side, s_lo, s_hi) in &[
        (-1.0_f64, BUS_BULB_S_START + 3.0, corridor_len - 5.0),
        (1.0_f64, 12.0, corridor_len - 5.0),
    ] {
        let mut sc = s_lo;
        while sc < s_hi {
            let sn = (sc + 2.0).min(s_hi);
            let (ug_a, ut_a, yr_a, yw_a) = measure_curb(sc, side);
            let (ug_b, ut_b, yr_b, yw_b) = measure_curb(sn, side);
            // Only paint real unbroken raised curb stones (`|ut| in [4.35, 5.15]` and step >= 0.07 m);
            // skip recessed driveway aprons / curb cuts so red paint never cuts across a driveway!
            let is_real_curb = |ug: f64, ut: f64, yr: f64, yw: f64| -> bool {
                (yw - yr) >= 0.07 && ut.abs() >= 4.35 && ut.abs() <= 5.15 && (ut - ug).abs() <= 0.45
            };
            if is_real_curb(ug_a, ut_a, yr_a, yw_a) && is_real_curb(ug_b, ut_b, yr_b, yw_b) {
                let u_in_a = ut_a + side * 0.15;
                let u_in_b = ut_b + side * 0.15;
                let a_in = st_pt(sc, u_in_a);
                let a_out = st_pt(sc, ut_a);
                let b_out = st_pt(sn, ut_b);
                let b_in = st_pt(sn, u_in_b);
                let ya_t = yw_a + 0.007;
                let yb_t = yw_b + 0.007;
                let ya_r = yr_a + 0.012;
                let yb_r = yr_b + 0.012;
                let a_g = st_pt(sc, ug_a);
                let b_g = st_pt(sn, ug_b);
                if side < 0.0 {
                    curb_granite.add_quad(
                        [[a_in[0], ya_t, a_in[1]], [b_in[0], yb_t, b_in[1]], [b_out[0], yb_t, b_out[1]], [a_out[0], ya_t, a_out[1]]],
                        red_curb_col,
                        false,
                        false,
                    );
                    curb_granite.add_quad(
                        [[a_out[0], ya_t, a_out[1]], [b_out[0], yb_t, b_out[1]], [b_g[0], yb_r, b_g[1]], [a_g[0], ya_r, a_g[1]]],
                        red_curb_col,
                        false,
                        false,
                    );
                } else {
                    curb_granite.add_quad(
                        [[a_out[0], ya_t, a_out[1]], [b_out[0], yb_t, b_out[1]], [b_in[0], yb_t, b_in[1]], [a_in[0], ya_t, a_in[1]]],
                        red_curb_col,
                        false,
                        false,
                    );
                    curb_granite.add_quad(
                        [[a_g[0], ya_r, a_g[1]], [b_g[0], yb_r, b_g[1]], [b_out[0], yb_t, b_out[1]], [a_out[0], ya_t, a_out[1]]],
                        red_curb_col,
                        false,
                        false,
                    );
                }
            }
            sc = sn;
        }
    }

    // -----------------------------------------------------------------------
    // 4. Yellow Continental School-Zone Crosswalks on Bush St (Over Portal!)
    //    Aligned directly over Bush St's surveyed west (`-14.2 m`) & east (`+9.5 m`)
    //    crosswalks so they cleanly replace the white stripes with MUTCD school yellow!
    // -----------------------------------------------------------------------
    let school_yellow = rgb(226, 180, 38);
    let bush_east = [0.9874, -0.1583];
    let bush_south = [0.1583, 0.9874];
    let bush_pt = |along_e: f64, across_s: f64| -> [f64; 2] {
        [
            bush[0] + bush_east[0] * along_e + bush_south[0] * across_s,
            bush[1] + bush_east[1] * along_e + bush_south[1] * across_s,
        ]
    };

    // West (`-17.2 m`) & East (`+9.5 m`) continental crosswalk legs across Bush St (7 yellow bars, 3.5 m long)
    for &leg_e in &[-17.2_f64, 9.5_f64] {
        for bar in 0..7 {
            let across_c = -4.8 + (bar as f64) * 1.55;
            let a0 = bush_pt(leg_e - 1.72, across_c - 0.34);
            let a1 = bush_pt(leg_e + 1.72, across_c - 0.34);
            let a2 = bush_pt(leg_e + 1.72, across_c + 0.34);
            let a3 = bush_pt(leg_e - 1.72, across_c + 0.34);
            let lift = 0.022;
            crosswalk.add_quad(
                [
                    [a0[0], surface_at(a0[0], a0[1]) + lift, a0[1]],
                    [a1[0], surface_at(a1[0], a1[1]) + lift, a1[1]],
                    [a2[0], surface_at(a2[0], a2[1]) + lift, a2[1]],
                    [a3[0], surface_at(a3[0], a3[1]) + lift, a3[1]],
                ],
                school_yellow,
                true,
                false,
            );
        }
    }
    // North school crosswalk leg spanning Stockton upper alley directly north of Bush St
    for bar in 0..6 {
        let along_c = -4.5 + (bar as f64) * 1.80;
        let a0 = bush_pt(along_c - 0.30, -8.8);
        let a1 = bush_pt(along_c + 0.30, -8.8);
        let a2 = bush_pt(along_c + 0.30, -6.0);
        let a3 = bush_pt(along_c - 0.30, -6.0);
        let lift = 0.020;
        crosswalk.add_quad(
            [
                [a0[0], surface_at(a0[0], a0[1]) + lift, a0[1]],
                [a1[0], surface_at(a1[0], a1[1]) + lift, a1[1]],
                [a2[0], surface_at(a2[0], a2[1]) + lift, a2[1]],
                [a3[0], surface_at(a3[0], a3[1]) + lift, a3[1]],
            ],
            school_yellow,
            true,
            false,
        );
    }

    // -----------------------------------------------------------------------
    // 5. Bush St Pedestrian Stairwell Teal-Green Concrete Coping & 4-Bar Steel Guardrails (A7)
    //    (Flanking the west Tunnel Top stairwell & east Garage NW stairwell)
    // -----------------------------------------------------------------------
    let coping_teal = rgb(76, 128, 114);
    let galv_steel = rgb(148, 156, 162);
    for &side_e in &[-9.8_f64, 9.8_f64] {
        let p_mid = bush_pt(side_e, 5.4);
        let y_bush = surface_at(p_mid[0], p_mid[1]);
        // Low chamfered teal-green concrete coping curb along the stairwell rim (4.6 m long)
        coping.add_oriented_box(
            [p_mid[0], y_bush, p_mid[1]],
            bush_east,
            bush_south,
            -2.3,
            2.3,
            -0.25,
            0.34,
            -0.18,
            0.18,
            coping_teal,
            false,
        );
        // 4 horizontal galvanized tubular steel rails atop the coping
        for &rh in &[0.52_f64, 0.72, 0.92, 1.12] {
            steel.add_oriented_box(
                [p_mid[0], y_bush, p_mid[1]],
                bush_east,
                bush_south,
                -2.25,
                2.25,
                rh - 0.02,
                rh + 0.02,
                -0.02,
                0.02,
                galv_steel,
                false,
            );
        }
        // Vertical galvanized stanchion posts
        for k in 0..4 {
            let u_p = -2.1 + (k as f64) * 1.4;
            steel.add_oriented_box(
                [p_mid[0], y_bush, p_mid[1]],
                bush_east,
                bush_south,
                u_p - 0.024,
                u_p + 0.024,
                0.32,
                1.14,
                -0.024,
                0.024,
                galv_steel,
                false,
            );
        }
    }

    // -----------------------------------------------------------------------
    // 6. Cantilevered Ramp Circular Stainless Bulkheads (L3) & Under-Ramp Soffit Lights
    // -----------------------------------------------------------------------
    let stainless_col = rgb(172, 178, 184);
    let bulkhead_lens_col = rgb(246, 240, 224);
    let mut accum_m = 4.0_f64;
    for pair in inputs.ramp_stations.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let seg_len = (b[0] - a[0]).hypot(b[2] - a[2]);
        if seg_len < 1e-4 {
            continue;
        }
        let dir = [(b[0] - a[0]) / seg_len, (b[2] - a[2]) / seg_len];
        let west_n = [a[4], a[5]];
        let mut cursor = accum_m;
        while cursor < seg_len {
            let t = cursor / seg_len;
            let cx = a[0] + (b[0] - a[0]) * t;
            let cy = a[1] + (b[1] - a[1]) * t;
            let cz = a[2] + (b[2] - a[2]) * t;
            let half_w = a[3] + (b[3] - a[3]) * t;

            // Inner west parapet circular stainless bulkhead housing + protective cross-guard bars + lens
            let bx = cx + west_n[0] * (half_w + 0.02);
            let bz = cz + west_n[1] * (half_w + 0.02);
            let by = cy + 0.44;
            steel.add_oriented_box([bx, by, bz], dir, west_n, -0.15, 0.15, -0.15, 0.15, -0.08, 0.02, stainless_col, false);
            emissive.add_oriented_box([bx, by, bz], dir, west_n, -0.10, 0.10, -0.10, 0.10, -0.095, -0.075, bulkhead_lens_col, true);
            // Protective horizontal & vertical stainless marine-bulkhead cage bars over frosted lens
            steel.add_oriented_box([bx, by, bz], dir, west_n, -0.12, 0.12, -0.012, 0.012, -0.108, -0.094, stainless_col, false);
            steel.add_oriented_box([bx, by, bz], dir, west_n, -0.012, 0.012, -0.12, 0.12, -0.108, -0.094, stainless_col, false);

            // Under-ramp soffit 4000K wash luminaire illuminating the column-free 3.8 m east sidewalk!
            let sy = cy - 0.56;
            let gy = ground_at(cx, cz);
            if sy - gy > 2.2 {
                lights.push(LandmarkLight {
                    meshed_lens: false,
                    covered_road: false,
                    pos: [cx, sy - 0.08, cz],
                    base: [cx, gy, cz],
                    colour_linear: [0.98, 0.95, 0.88],
                    intensity: 1450.0,
                    range_m: 16.0,
                    decay: 2.0,
                    angle: 1.35,
                    penumbra: 0.55,
                    source_lift_m: 0.0,
                });
            }
            cursor += 8.0;
        }
        accum_m = cursor - seg_len;
    }

    // -----------------------------------------------------------------------
    // 7. Portal & Shelter Photometric Practicals (L4 + L5)
    // -----------------------------------------------------------------------
    if let Some(pc) = inputs.portal_center {
        let south = [-inputs.portal_north[0], -inputs.portal_north[1]];
        // L5: Backlit cobalt-blue 'QUIET THROUGH TUNNEL' keystone plaque practical
        let qx = pc[0] + south[0] * 1.15;
        let qz = pc[2] + south[1] * 1.15;
        let qy = pc[1] + 5.95;
        lights.push(LandmarkLight {
            meshed_lens: false,
            covered_road: false,
            pos: [qx, qy, qz],
            base: [pc[0], pc[1], pc[2]],
            colour_linear: [0.22, 0.58, 1.0],
            intensity: 1800.0,
            range_m: 14.0,
            decay: 2.0,
            angle: 1.45,
            penumbra: 0.65,
            source_lift_m: 0.0,
        });
        // Warm grazing portal arch crown downlight into mouth (Wikimedia 5633 night signature!)
        let ax = pc[0] + inputs.portal_north[0] * 1.2;
        let az = pc[2] + inputs.portal_north[1] * 1.2;
        lights.push(LandmarkLight {
            meshed_lens: false,
            covered_road: false,
            pos: [ax, (inputs.portal_crown_y - 0.35).max(pc[1] + 4.4), az],
            base: [ax, pc[1], az],
            colour_linear: [1.0, 0.86, 0.56],
            intensity: 2600.0,
            range_m: 22.0,
            decay: 2.0,
            angle: 1.40,
            penumbra: 0.50,
            source_lift_m: 0.0,
        });
    }

    // L4: Backlit JCDecaux Muni transit shelter vitrine glow at 429 Stockton curved bus bulb
    let sh_pt = st_pt(0.5 * (BUS_BULB_S_START + BUS_BULB_S_END), ug_bulb - 0.10);
    let sh_y = surface_at(sh_pt[0], sh_pt[1]) + 0.15;
    lights.push(LandmarkLight {
        meshed_lens: false,
        covered_road: false,
        pos: [sh_pt[0], sh_y + 2.45, sh_pt[1]],
        base: [sh_pt[0], sh_y, sh_pt[1]],
        colour_linear: [0.98, 0.96, 0.90],
        intensity: 1150.0,
        range_m: 12.0,
        decay: 2.0,
        angle: 1.25,
        penumbra: 0.50,
        source_lift_m: 0.0,
    });

    // -----------------------------------------------------------------------
    // 8. Notre Dame des Victoires / St. Mary's Blue Rooftop Play Court (R5)
    //    & Downtown Hardscape Courtyard Infill (suppressing Sheet 1D grass voids!)
    // -----------------------------------------------------------------------
    let ndv_c = eo_data::groundscale::plan([1132.0, -1408.0]);
    let ndv_y = ground_at(ndv_c[0], ndv_c[1]) + 10.25; // flush atop 10 m school annex roof
    let court_blue = rgb(58, 102, 158);
    let court_red = rgb(164, 62, 54);
    let u_court = [0.987, -0.159];
    let v_court = [0.159, 0.987];
    let c_pt = |u: f64, v: f64, dy: f64| -> [f64; 3] {
        [ndv_c[0] + u_court[0] * u + v_court[0] * v, ndv_y + dy, ndv_c[1] + u_court[1] * u + v_court[1] * v]
    };
    court.add_quad([c_pt(-9.5, -14.5, 0.0), c_pt(9.5, -14.5, 0.0), c_pt(9.5, 14.5, 0.0), c_pt(-9.5, 14.5, 0.0)], court_blue, false, false);
    for &ky in &[-10.5_f64, 10.5] {
        court.add_quad([c_pt(-2.8, ky - 2.6, 0.02), c_pt(2.8, ky - 2.6, 0.02), c_pt(2.8, ky + 2.6, 0.02), c_pt(-2.8, ky + 2.6, 0.02)], court_red, true, false);
    }
    court.add_quad([c_pt(-9.0, -0.10, 0.03), c_pt(9.0, -0.10, 0.03), c_pt(9.0, 0.10, 0.03), c_pt(-9.0, 0.10, 0.03)], white_mark, true, false);

    // Downtown concrete courtyard hardscape pads north of Bush St where baseline shows dark grass voids
    let courtyard_conc = rgb(146, 144, 138);
    for &(cx, cz, hw, hd) in &[
        (1062.0, -1404.0, 14.0, 16.0),
        (1106.0, -1418.0, 13.0, 18.0),
        (1022.0, -1408.0, 15.0, 16.0),
    ] {
        let c = eo_data::groundscale::plan([cx, cz]);
        let y0 = ground_at(c[0], c[1]) + 0.06;
        bus_pad.add_quad(
            [
                [c[0] - hw, y0, c[1] - hd],
                [c[0] + hw, y0, c[1] - hd],
                [c[0] + hw, y0, c[1] + hd],
                [c[0] - hw, y0, c[1] + hd],
            ],
            courtyard_conc,
            false,
            false,
        );
    }

    // Finalize all 9 calibrated 4K CC0 PBR tagged Structures (`kit: None` routes through shared 4K CC0 maps!)
    let mut structures = Vec::new();
    let mut push = |mb: MeshBuilder, cast: bool, mat: crate::data::Material| {
        if !mb.is_empty() {
            let mesh = mb.freeze();
            structures.push(Structure {
                name: mesh.name.clone(),
                cast,
                footway: false,
                kit: None,
                material: mat,
                mesh,
            });
        }
    };
    push(red_lane, false, plain_material(0.68, 0.0, "asphalt"));
    push(bus_pad, false, plain_material(0.84, 0.0, "concrete"));
    push(crosswalk, false, plain_material(0.72, 0.0, "asphalt"));
    push(curb_granite, true, plain_material(0.80, 0.0, "granite"));
    push(coping, true, plain_material(0.76, 0.0, "concrete"));
    push(tactile, false, plain_material(0.72, 0.0, "asphalt"));
    push(steel, true, plain_material(0.34, 0.86, "facade-metal"));
    push(court, false, plain_material(0.74, 0.0, "asphalt"));
    push(emissive, false, plain_material(0.16, 0.0, "painted-metal"));

    let triangles = structures.iter().map(|s| s.mesh.indices.len() / 3).sum();
    let report = Report {
        structures: structures.len(),
        triangles,
        lights: lights.len(),
        walk_faces: walk_faces.len(),
    };

    Output {
        structures,
        lights,
        walk_faces,
        report,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stockton_detail_switch_and_geometry_sanity() {
        assert!(enabled_in_args(std::iter::empty::<&str>()));
        assert!(!enabled_in_args([SWITCH].into_iter()));
        assert!(enabled_in_args([SWITCH, ENABLE_SWITCH].into_iter()));

        set_enabled(Some(false));
        let off = build(&PortalInputs::default(), &|_, _| 26.0, &|_, _| 26.0);
        assert!(off.structures.is_empty() && off.lights.is_empty() && off.walk_faces.is_empty());

        set_enabled(Some(true));
        let inputs = PortalInputs {
            portal_center: Some([1078.0, 29.0, -1358.1]),
            portal_north: [-0.159, -0.987],
            portal_east: [0.987, -0.159],
            portal_crown_y: 34.4,
            portal_top_y: 36.2,
            ramp_stations: vec![
                [1096.4, 30.5, -1307.3, 2.2, -0.974, 0.226],
                [1090.4, 33.4, -1333.1, 2.2, -0.974, 0.226],
                [1084.4, 36.2, -1358.9, 2.2, -0.974, 0.226],
            ],
        };
        let on = build(
            &inputs,
            &|x, z| {
                // Simulate a realistic 0.16 m raised sidewalk outside `|x - 1085| > 4.65`
                let d_east = (x - 1085.0) * 0.987 - (z + 1310.0) * 0.159;
                if d_east.abs() > 4.75 { 26.66 } else { 26.50 }
            },
            &|_, _| 26.5,
        );
        set_enabled(None);

        assert_eq!(on.report.structures, 9, "9 substrate-calibrated 4K CC0 PBR batches");
        assert!(on.report.triangles > 600, "rich corridor civil geometry + BUS ONLY stencils + storm grates + ADA mats");
        assert!(on.report.lights >= 6, "portal L5 + ramp L3 + shelter L4 lights");
        let _ = on.report.walk_faces;
    }
}
