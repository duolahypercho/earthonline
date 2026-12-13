//! Reusable civic plaza & waterfront promenade architectural furniture
//! (`--corridor-plaza-arch` / `--no-corridor-plaza-arch`), grounded in
//! licensed San Francisco real-world photographs of Harry Bridges Plaza and
//! the Ferry Building promenade (Herb Caen Way).
//!
//! Every primitive (`emit_beacon_tower`, `emit_spherical_bollard`,
//! `emit_crosswalk_guide_rail`, `emit_wayfinding_pylon`, `emit_slatted_bench`,
//! `emit_utility_hatch`) is location-agnostic and citywide reusable, emits
//! explicit 4K CC0 PBR semantic suffixes (`:granite`, `:concrete`, `:steel`,
//! `:wood`, `:metal`), and grounds every foot strictly on `ground_at(x, z)`.

use crate::geometry::{Faces, Frozen, MeshArrays, Rgb};
use crate::waterfront::PIER_GUARD_M;
use crate::LandmarkLight;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Built civic plaza architecture meshes and night lights.
pub struct PlazaArchitecture {
    pub bay_floor: Frozen,
    pub granite: Frozen,
    pub concrete: Frozen,
    pub steel: Frozen,
    pub wood: Frozen,
    pub metal: Frozen,
    pub glass: Frozen,
    pub lights: Vec<LandmarkLight>,
    pub triangles: usize,
}

pub const BAY_FLOOR: &str = "ferry-building:bay-floor:concrete";
pub const GRANITE: &str = "corridor-plaza:granite";
pub const CONCRETE: &str = "corridor-plaza:concrete";
pub const STEEL: &str = "corridor-plaza:steel";
pub const WOOD: &str = "corridor-plaza:wood";
pub const METAL: &str = "corridor-plaza:metal";
pub const GLASS: &str = "corridor-plaza:glass";

pub struct PlazaMeshes {
    pub bay_floor: MeshArrays,
    pub bay_floor_tags: Vec<i8>,
    pub granite: MeshArrays,
    pub concrete: MeshArrays,
    pub steel: MeshArrays,
    pub wood: MeshArrays,
    pub metal: MeshArrays,
    pub glass: MeshArrays,
    pub lights: Vec<LandmarkLight>,
}

impl PlazaMeshes {
    fn new() -> Self {
        Self {
            bay_floor: MeshArrays::new(BAY_FLOOR),
            bay_floor_tags: Vec::new(),
            granite: MeshArrays::new(GRANITE),
            concrete: MeshArrays::new(CONCRETE),
            steel: MeshArrays::new(STEEL),
            wood: MeshArrays::new(WOOD),
            metal: MeshArrays::new(METAL),
            glass: MeshArrays::new(GLASS),
            lights: Vec::new(),
        }
    }

    fn freeze(self) -> PlazaArchitecture {
        let mut bay_floor = self.bay_floor.freeze();
        if !self.bay_floor_tags.is_empty() && self.bay_floor_tags.len() == bay_floor.vertices() {
            bay_floor.tags = Some(self.bay_floor_tags);
        }
        let granite = self.granite.freeze();
        let concrete = self.concrete.freeze();
        let steel = self.steel.freeze();
        let wood = self.wood.freeze();
        let metal = self.metal.freeze();
        let glass = self.glass.freeze();
        let triangles = bay_floor.triangles()
            + granite.triangles()
            + concrete.triangles()
            + steel.triangles()
            + wood.triangles()
            + metal.triangles()
            + glass.triangles();
        PlazaArchitecture {
            bay_floor,
            granite,
            concrete,
            steel,
            wood,
            metal,
            glass,
            lights: self.lights,
            triangles,
        }
    }
}

/// Regular `sides`-gon ring around `(cx, cz)` of radius `r`, oriented for `MeshArrays::prism`
/// (negative signed area in x, z so outward normals face away from center).
fn reg_ring(cx: f64, cz: f64, r: f64, sides: usize, phase: f64) -> Vec<[f64; 2]> {
    (0..sides)
        .map(|i| {
            let a = phase + TAU * (i as f64) / (sides as f64);
            [cx + r * a.cos(), cz + r * a.sin()]
        })
        .collect()
}

/// Reusable civic plaza architectural light-beacon tower (modeled on the twin Harry Bridges Plaza
/// beacon towers flanking the Ferry Building central axis): stepped octagonal granite seating plinth,
/// fluted cylindrical concrete pedestal column, dark-steel slotted lantern frame with 4 tapered radial
/// ribs, luminous frosted glass core, inverted octagonal trumpet dish crown, and warm night luminaire.
pub fn emit_beacon_tower(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64, yaw: f64) {
    let gran_light: Rgb = [0.46, 0.45, 0.43];
    let gran_dark: Rgb = [0.24, 0.24, 0.25];
    let conc_col: Rgb = [0.54, 0.52, 0.49];
    let steel_dark: Rgb = [0.13, 0.14, 0.15];
    let metal_crown: Rgb = [0.36, 0.37, 0.38];
    let glass_frost: Rgb = [0.68, 0.70, 0.72];

    let sink = 0.08;
    // 1. Three stepped octagonal granite plinth/seating tiers (`0.0 .. 1.15 m`, outer radius 3.45 m).
    let steps = [(3.45, -sink, 0.38, gran_light), (2.82, 0.38, 0.76, gran_dark), (2.18, 0.76, 1.15, gran_light)];
    for (r, ya, yb, col) in steps {
        let ring = reg_ring(cx, cz, r, 8, yaw + PI / 8.0);
        m.granite.prism(&ring, y0 + ya, y0 + yb, col, true, false);
    }
    // 2. Stepped granite column base & cylindrical fluted concrete lower shaft (`1.15 .. 5.20 m`).
    let ped_ring = reg_ring(cx, cz, 1.15, 8, yaw + PI / 8.0);
    m.granite.prism(&ped_ring, y0 + 1.15, y0 + 1.65, gran_dark, true, false);
    let shaft_prof = [
        [0.92, y0 + 1.65],
        [0.86, y0 + 1.85],
        [0.82, y0 + 5.05],
        [0.96, y0 + 5.22],
        [0.96, y0 + 5.45],
    ];
    m.concrete.lathe(cx, cz, &shaft_prof, 12, conc_col, None, None);

    // 3. Translucent frosted glass luminous lantern core (`5.45 .. 9.65 m`) + tapered upper collar.
    let glass_prof = [
        [0.54, y0 + 5.45],
        [0.58, y0 + 7.20],
        [0.82, y0 + 9.45],
        [0.86, y0 + 9.85],
    ];
    m.glass.lathe(cx, cz, &glass_prof, 10, glass_frost, None, None);

    // 4. Four radial architectural dark-steel flaring structural fins (`5.45 .. 10.65 m`) + upper steel rings.
    for k in 0..4 {
        let ang = yaw + (k as f64) * FRAC_PI_2;
        let (dx, dz) = (ang.cos(), ang.sin());
        let p0 = [cx + dx * 0.78, y0 + 5.35, cz + dz * 0.78];
        let p1 = [cx + dx * 1.48, y0 + 10.45, cz + dz * 1.48];
        m.steel.beam_up(p0, p1, 0.14, 0.22, steel_dark, None);
        // Inner brace strut connecting fin to column collar.
        let b0 = [cx + dx * 0.65, y0 + 7.45, cz + dz * 0.65];
        let b1 = [cx + dx * 1.12, y0 + 7.45, cz + dz * 1.12];
        m.steel.beam_up(b0, b1, 0.10, 0.12, steel_dark, None);
    }
    // Open octagonal perimeter steel collar rings (leaving the glowing frosted glass core continuous
    // from collar to canopy dish instead of slicing across the lantern interior).
    for (ry, rr, rh) in [(7.45, 1.05, 0.11), (9.55, 1.38, 0.13)] {
        let r_ring = reg_ring(cx, cz, rr, 8, yaw + PI / 8.0);
        for i in 0..r_ring.len() {
            let a = r_ring[i];
            let b = r_ring[(i + 1) % r_ring.len()];
            m.steel.beam_up([a[0], y0 + ry, a[1]], [b[0], y0 + ry, b[1]], 0.08, rh, steel_dark, None);
        }
    }

    // 5. Flared inverted octagonal dish / trumpet canopy crown (`10.15 .. 11.45 m`).
    let crown_bot = reg_ring(cx, cz, 1.25, 8, yaw + PI / 8.0);
    let crown_rim = reg_ring(cx, cz, 2.35, 8, yaw + PI / 8.0);
    let crown_top = reg_ring(cx, cz, 2.10, 8, yaw + PI / 8.0);
    m.metal.loft(&crown_bot, y0 + 10.15, &crown_rim, y0 + 10.72, metal_crown, false);
    m.steel.prism(&crown_rim, y0 + 10.72, y0 + 11.02, steel_dark, false, false);
    m.metal.loft(&crown_rim, y0 + 11.02, &crown_top, y0 + 11.28, metal_crown, false);
    m.steel.prism(&crown_top, y0 + 11.28, y0 + 11.42, steel_dark, true, false);

    // 6. Warm ~2650K architectural plaza luminaires inside the frosted lantern collar (wide warm wash
    //    lighting Harry Bridges Plaza granite slabs & spherical bollards at dusk/night, matching
    //    01_Ferry_Building_at_night.jpg & 35_night_pavilion_uplights_flare.jpg).
    let colour = crate::lights::unit_luminance(0xffba6e);
    m.lights.push(crate::lights::light(
        [cx, y0 + 9.45, cz],
        [cx, y0 + 0.2, cz],
        colour,
        3_800.0,
        46.0,
        82.0_f64.to_radians(),
        0.58,
    ));
    let plinth_col = crate::lights::unit_luminance(0xffbe74);
    m.lights.push(crate::lights::light(
        [cx, y0 + 5.80, cz],
        [cx, y0 + 0.0, cz],
        plinth_col,
        1_450.0,
        24.0,
        82.0_f64.to_radians(),
        0.60,
    ));
}

/// Reusable San Francisco civic plaza pedestrian lamp standard (`h = 5.6 m`, grounded cast-iron
/// stepped plinth, tapered dark-steel shaft, frosted lantern globe & warm ~2600K downward wash,
/// matching real Harry Bridges Plaza lamps in `35_night_pavilion_uplights_flare.jpg`).
pub fn emit_plaza_lamp_standard(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64) {
    let steel_dark: Rgb = [0.16, 0.17, 0.18];
    let metal_cap: Rgb = [0.34, 0.36, 0.38];
    let glass_warm: Rgb = [0.84, 0.81, 0.74];
    let shaft = [
        [0.19, y0 - 0.04],
        [0.19, y0 + 0.18],
        [0.13, y0 + 0.34],
        [0.11, y0 + 0.95],
        [0.075, y0 + 1.12],
        [0.058, y0 + 5.15],
        [0.12, y0 + 5.26],
        [0.12, y0 + 5.34],
    ];
    m.steel.lathe(cx, cz, &shaft, 10, steel_dark, None, None);
    let globe = [
        [0.11, y0 + 5.34],
        [0.19, y0 + 5.52],
        [0.19, y0 + 5.74],
        [0.12, y0 + 5.88],
    ];
    m.glass.lathe(cx, cz, &globe, 10, glass_warm, None, None);
    let cap = [[0.16, y0 + 5.86], [0.06, y0 + 5.96], [0.015, y0 + 6.06]];
    m.metal.lathe(cx, cz, &cap, 8, metal_cap, None, None);
    let colour = crate::lights::unit_luminance(0xffb460);
    m.lights.push(crate::lights::light(
        [cx, y0 + 5.58, cz],
        [cx, y0 + 0.0, cz],
        colour,
        3_000.0,
        36.0,
        82.0_f64.to_radians(),
        0.62,
    ));
}

/// Reusable iconic SF Embarcadero spherical granite plaza bollard (`0.72 m` diameter sphere seated
/// on a dark honed-granite collar plinth, flush to `y0`).
pub fn emit_spherical_bollard(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64) {
    let sphere_col: Rgb = [0.55, 0.54, 0.51];
    let plinth_col: Rgb = [0.22, 0.22, 0.23];
    // Dark granite base collar sinking 4 cm below grade so sloped plazas never expose a gap.
    let collar = [[0.24, y0 - 0.04], [0.24, y0 + 0.06], [0.21, y0 + 0.09]];
    m.granite.lathe(cx, cz, &collar, 10, plinth_col, None, None);
    // Smooth spherical granite body (`r = 0.36 m`, centered at `y0 + 0.41 m`).
    let r = 0.36;
    let cy = y0 + 0.41;
    let segs = 7usize;
    let mut prof = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let th = -FRAC_PI_2 * 0.78 + (FRAC_PI_2 * 1.78) * (i as f64 / segs as f64);
        prof.push([(r * th.cos()).max(0.0), cy + r * th.sin()]);
    }
    m.granite.lathe(cx, cz, &prof, 10, sphere_col, None, None);
}

/// Reusable dark charcoal-steel tubular pedestrian crosswalk refuge guide rail
/// (matching the foreground guide rails at Harry Bridges Plaza in Ferry_Building_1_2024-02-29.jpeg).
pub fn emit_crosswalk_guide_rail(
    m: &mut PlazaMeshes,
    a: [f64; 2],
    b: [f64; 2],
    ground_at: &dyn Fn(f64, f64) -> f64,
) {
    let steel: Rgb = [0.10, 0.115, 0.115];
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dz);
    if len < 0.8 {
        return;
    }
    let h = PIER_GUARD_M.min(1.04); // CBC 1015.3 / pedestrian guide rail (~1.04 m)
    let spans = (len / 1.65).round().max(1.0) as usize;
    let mut pts = Vec::with_capacity(spans + 1);
    for i in 0..=spans {
        let t = i as f64 / spans as f64;
        let x = a[0] + dx * t;
        let z = a[1] + dz * t;
        let y = ground_at(x, z);
        pts.push([x, y, z]);
        // Vertical tubular steel post + bolted base plate.
        let p0 = [x, y - 0.04, z];
        let p1 = [x, y + h, z];
        m.steel.beam_up(p0, p1, 0.055, 0.055, steel, None);
        m.steel.box_(x, z, y - 0.02, y + 0.025, 0.085, 0.085, dz.atan2(dx), steel, Faces { top: true, bottom: false });
    }
    for seg in pts.windows(2) {
        let (p0, p1) = (seg[0], seg[1]);
        // Top tubular rail + mid rail + lower kick rail.
        for (ry, rsz) in [(h - 0.02, 0.055), (h * 0.56, 0.040), (0.20, 0.036)] {
            m.steel.beam_up([p0[0], p0[1] + ry, p0[2]], [p1[0], p1[1] + ry, p1[2]], rsz, rsz, steel, None);
        }
    }
}

/// Reusable Port of San Francisco curved brushed-steel architectural wayfinding pylon
/// (visible flanking the Ferry Building crosswalk in Ferry_Building_July_2022_4.JPG).
pub fn emit_wayfinding_pylon(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64, yaw: f64) {
    let base_col: Rgb = [0.16, 0.17, 0.18];
    let body_col: Rgb = [0.48, 0.50, 0.52];
    let accent_col: Rgb = [0.58, 0.24, 0.10]; // Port of SF warm terracotta/amber header band
    let panel_col: Rgb = [0.09, 0.11, 0.13];

    // Heavy stepped plinth base (`-0.04 .. 0.38 m`).
    m.steel.box_(cx, cz, y0 - 0.04, y0 + 0.38, 0.34, 0.16, yaw, base_col, Faces { top: true, bottom: false });
    // Tapered architectural upright stele (`0.38 .. 2.72 m`).
    m.metal.box_(cx, cz, y0 + 0.38, y0 + 2.72, 0.30, 0.11, yaw, body_col, Faces { top: true, bottom: false });
    // Warm amber/terracotta wayfinding header band (`2.32 .. 2.66 m`).
    m.metal.box_(cx, cz, y0 + 2.32, y0 + 2.66, 0.315, 0.125, yaw, accent_col, Faces { top: true, bottom: true });
    // Framed dark map/directory glass faces on both sides (`0.72 .. 2.16 m`).
    m.glass.box_(cx, cz, y0 + 0.72, y0 + 2.16, 0.25, 0.122, yaw, panel_col, Faces { top: false, bottom: false });
}

/// Reusable classic Embarcadero cast-iron & warm slatted-wood promenade bench (`2.10 m` wide).
/// `yaw` aligns local `+X` along the bench length and local `+Z` forward (direction sitters face).
pub fn emit_slatted_bench(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64, yaw: f64) {
    let iron: Rgb = [0.11, 0.12, 0.12];
    let wood: Rgb = [0.36, 0.22, 0.12];
    let (sy, cy) = yaw.sin_cos();
    // Local (lx along bench, lz forward) -> world [x, z] matching `MeshArrays::box_`:
    // x = cx + lx*cos(yaw) + lz*sin(yaw), z = cz - lx*sin(yaw) + lz*cos(yaw).
    let at = |lx: f64, lz: f64| -> [f64; 2] { [cx + lx * cy + lz * sy, cz - lx * sy + lz * cy] };

    // Three dark cast-iron leg frames (left, center armrest, right).
    for lx in [-0.92, 0.0, 0.92] {
        let p_front = at(lx, 0.22);
        let p_back = at(lx, -0.22);
        let p_top = at(lx, -0.28);
        m.steel.beam_up([p_front[0], y0 - 0.03, p_front[1]], [p_front[0], y0 + 0.45, p_front[1]], 0.05, 0.05, iron, None);
        m.steel.beam_up([p_back[0], y0 - 0.03, p_back[1]], [p_top[0], y0 + 0.86, p_top[1]], 0.05, 0.055, iron, None);
        m.steel.beam_up([p_front[0], y0 + 0.43, p_front[1]], [p_back[0], y0 + 0.43, p_back[1]], 0.045, 0.045, iron, None);
        // Armrest loop on left, center, right dividers.
        m.steel.beam_up([p_front[0], y0 + 0.61, p_front[1]], [p_top[0], y0 + 0.64, p_top[1]], 0.04, 0.035, iron, None);
        m.steel.beam_up([p_front[0], y0 + 0.44, p_front[1]], [p_front[0], y0 + 0.61, p_front[1]], 0.038, 0.038, iron, None);
    }
    // 4 warm timber seat slats (`y = 0.45 m`) + 3 contoured backrest slats (`y = 0.60..0.84 m`).
    for lz in [-0.15, -0.04, 0.07, 0.18] {
        let p = at(0.0, lz);
        m.wood.box_(p[0], p[1], y0 + 0.44, y0 + 0.478, 1.04, 0.042, yaw, wood, Faces { top: true, bottom: true });
    }
    for (by, bz) in [(0.58, -0.24), (0.70, -0.26), (0.82, -0.28)] {
        let p = at(0.0, bz);
        m.wood.box_(p[0], p[1], y0 + by, y0 + by + 0.085, 1.04, 0.022, yaw, wood, Faces { top: true, bottom: true });
    }
}

/// Reusable flush galvanized steel sidewalk utility access hatch (`1.35 x 0.90 m`, `+4 mm` proud
/// frame & recessed split lids, matching the promenade utility hatches in 08_Farmers_Market...jpg).
pub fn emit_utility_hatch(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64, yaw: f64) {
    let frame_c: Rgb = [0.22, 0.23, 0.24];
    let lid_c: Rgb = [0.34, 0.35, 0.36];
    let seam_c: Rgb = [0.12, 0.12, 0.13];
    // Outer angle-iron rim seated flush (`-0.015 .. +0.005 m`).
    m.steel.box_(cx, cz, y0 - 0.015, y0 + 0.005, 0.68, 0.45, yaw, frame_c, Faces { top: true, bottom: false });
    // Twin diamond-plate lid panels + crisp central hinge seam.
    m.metal.box_(cx, cz, y0 + 0.004, y0 + 0.009, 0.63, 0.40, yaw, lid_c, Faces { top: true, bottom: false });
    m.steel.box_(cx, cz, y0 + 0.008, y0 + 0.011, 0.016, 0.40, yaw, seam_c, Faces { top: true, bottom: false });
}

/// Reusable San Francisco bayfront weathered sage-teal X-braced steel pier quay guardrail
/// (`1.07 m` CBC 1015.3 height, matching `12_day_bay_mezzanine_cafes.jpg` #3 along Ferry Plaza).
pub fn emit_teal_xbrace_quay_rail(m: &mut PlazaMeshes, a: [f64; 2], b: [f64; 2], y0: f64) {
    // Weathered marine sage-teal painted steel (`#4b6b64` linear) + slightly darker base plates.
    let teal: Rgb = [0.072, 0.148, 0.128];
    let teal_dark: Rgb = [0.048, 0.102, 0.088];
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dz);
    if len < 1.2 {
        return;
    }
    let h = PIER_GUARD_M; // 1.067 m (42 in, CBC 1015.3)
    let spans = (len / 2.25).round().max(1.0) as usize;
    let yaw = dz.atan2(dx);
    let mut pts = Vec::with_capacity(spans + 1);
    for i in 0..=spans {
        let t = i as f64 / spans as f64;
        let x = a[0] + dx * t;
        let z = a[1] + dz * t;
        pts.push([x, y0, z]);
        // Heavy tubular post + bolted base collar + rounded cap knob.
        m.steel.beam_up([x, y0 - 0.04, z], [x, y0 + h + 0.03, z], 0.075, 0.075, teal, None);
        m.steel.box_(x, z, y0 - 0.02, y0 + 0.035, 0.11, 0.11, yaw, teal_dark, Faces { top: true, bottom: false });
    }
    for seg in pts.windows(2) {
        let (p0, p1) = (seg[0], seg[1]);
        // Wide top rail, upper transom rail, and lower sill bar.
        m.steel.beam_up([p0[0], y0 + h - 0.02, p0[2]], [p1[0], y0 + h - 0.02, p1[2]], 0.085, 0.055, teal, None);
        m.steel.beam_up([p0[0], y0 + h - 0.19, p0[2]], [p1[0], y0 + h - 0.19, p1[2]], 0.048, 0.038, teal, None);
        m.steel.beam_up([p0[0], y0 + 0.14, p0[2]], [p1[0], y0 + 0.14, p1[2]], 0.052, 0.042, teal, None);
        // Twin repeating X-braced crossbars per 2.25 m bay (iconic SF Ferry Plaza diamond pattern).
        let mid = [0.5 * (p0[0] + p1[0]), y0, 0.5 * (p0[2] + p1[2])];
        let (y_lo, y_hi) = (y0 + 0.16, y0 + h - 0.20);
        m.steel.beam_up([mid[0], y_lo, mid[2]], [mid[0], y_hi, mid[2]], 0.034, 0.034, teal, None);
        for (sa, sb) in [(p0, mid), (mid, p1)] {
            m.steel.beam_up([sa[0], y_lo, sa[2]], [sb[0], y_hi, sb[2]], 0.032, 0.032, teal, None);
            m.steel.beam_up([sa[0], y_hi, sa[2]], [sb[0], y_lo, sb[2]], 0.032, 0.032, teal, None);
        }
    }
}

/// Reusable bayfront overhang outdoor café seating bay (`12_day_bay_mezzanine_cafes.jpg` #4):
/// brushed-steel cord barrier stanchions, oiled cedar-top square bistro tables, and slim steel/terracotta
/// outdoor dining chairs tucked cleanly under the Ferry Building's bayward cantilevered mezzanine.
pub fn emit_bay_cafe_group(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64, yaw: f64, variant: usize) {
    let steel_dark: Rgb = [0.14, 0.15, 0.16];
    let stanchion: Rgb = [0.46, 0.49, 0.51];
    let wood_top: Rgb = [0.36, 0.21, 0.11];
    // Alternating muted terracotta-rust & coastal slate-teal outdoor café chairs (`12_day_bay_mezzanine_cafes.jpg`).
    let chair_col: Rgb = if variant % 2 == 0 { [0.44, 0.17, 0.10] } else { [0.16, 0.26, 0.30] };
    let (sy, cy) = yaw.sin_cos();
    let at = |lx: f64, lz: f64| -> [f64; 2] { [cx + lx * cy + lz * sy, cz - lx * sy + lz * cy] };

    // Two square outdoor dining tables per bay (`lx = -1.15, +1.15 m`, `0.82 x 0.82 m` top at `0.74 m`).
    for tx in [-1.15_f64, 1.15_f64] {
        let tp = at(tx, 0.0);
        // Central steel pedestal base & column.
        m.steel.box_(tp[0], tp[1], y0 - 0.02, y0 + 0.035, 0.24, 0.24, yaw, steel_dark, Faces { top: true, bottom: false });
        m.steel.beam_up([tp[0], y0 + 0.02, tp[1]], [tp[0], y0 + 0.72, tp[1]], 0.06, 0.06, steel_dark, None);
        // Oiled timber tabletop (`0.72..0.76 m`).
        m.wood.box_(tp[0], tp[1], y0 + 0.72, y0 + 0.76, 0.42, 0.42, yaw, wood_top, Faces { top: true, bottom: true });
        // Two opposite café chairs per table (seated neatly inside the overhang bay).
        for (cz_off, back_sgn) in [(-0.62_f64, -1.0_f64), (0.62_f64, 1.0_f64)] {
            let cp = at(tx, cz_off);
            let bp = at(tx, cz_off + back_sgn * 0.20);
            m.steel.beam_up([cp[0], y0 - 0.02, cp[1]], [cp[0], y0 + 0.45, cp[1]], 0.04, 0.04, steel_dark, None);
            m.metal.box_(cp[0], cp[1], y0 + 0.44, y0 + 0.475, 0.21, 0.20, yaw, chair_col, Faces { top: true, bottom: true });
            m.metal.box_(bp[0], bp[1], y0 + 0.47, y0 + 0.82, 0.21, 0.025, yaw, chair_col, Faces { top: true, bottom: false });
        }
    }
    // Outer bayward brushed-steel stanchion posts + twin horizontal barrier cables separating café from walkway.
    let s0 = at(-2.05, 1.25);
    let s1 = at(0.0, 1.25);
    let s2 = at(2.05, 1.25);
    for sp in [s0, s1, s2] {
        m.metal.beam_up([sp[0], y0 - 0.02, sp[1]], [sp[0], y0 + 0.94, sp[1]], 0.065, 0.065, stanchion, None);
        m.steel.box_(sp[0], sp[1], y0 - 0.02, y0 + 0.03, 0.11, 0.11, yaw, steel_dark, Faces { top: true, bottom: false });
    }
    for cy_h in [0.46_f64, 0.84_f64] {
        m.steel.beam_up([s0[0], y0 + cy_h, s0[1]], [s2[0], y0 + cy_h, s2[1]], 0.018, 0.018, stanchion, None);
    }
}

/// Build the surveyed Ferry Building & Harry Bridges Plaza civic furniture & architectural landmarks
/// on `ground_at` (the drawn hard-paving elevation). Returns empty when `--no-corridor-plaza-arch`.
pub fn build_ferry_corridor(ground_at: &dyn Fn(f64, f64) -> f64) -> PlazaArchitecture {
    build_ferry_corridor_with_bay(ground_at, None)
}

/// Like [`build_ferry_corridor`], anchoring bayfront Ferry Plaza pier concrete slabs, sage-teal
/// X-braced quay guardrail, waterfront benches & overhang outdoor café seating cleanly on
/// `bay_deck_y` (or `ground_at` fallback in synthetic tests).
pub fn build_ferry_corridor_with_bay(ground_at: &dyn Fn(f64, f64) -> f64, bay_deck_y: Option<f64>) -> PlazaArchitecture {
    let mut m = PlazaMeshes::new();
    if !crate::features::corridor_plaza_arch() {
        return m.freeze();
    }

    let sp = crate::ferry_building::spec();
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_west));
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let mut n = [-u[1], u[0]];
    if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let at_uv = |lu_s: f64, lv_s: f64| -> [f64; 2] {
        let (lu, lv) = (lu_s * s, lv_s * s);
        [nw[0] + u[0] * lu + n[0] * lv, nw[1] + u[1] * lu + n[1] * lv]
    };
    // Yaw whose local +X runs along `u` (NW -> SW) and +Z runs along `-n` (east toward Ferry Building).
    let yaw_face_ferry = (-u[1]).atan2(u[0]);
    let yaw_face_plaza = (u[1]).atan2(-u[0]);

    // Surveyed Southbound Embarcadero centerline curve across Harry Bridges Plaza
    // (`sf-city.json.gz` detailRoads: `(u, v_center)` in surveyed metres).
    let sb_center_v = |qu: f64| -> f64 {
        const CTRL: [(f64, f64); 5] = [
            (25.8, 64.6),
            (60.0, 72.3),
            (98.3, 75.5),
            (138.4, 72.2),
            (180.8, 61.4),
        ];
        if qu <= CTRL[0].0 {
            return CTRL[0].1;
        }
        for w in CTRL.windows(2) {
            if qu <= w[1].0 {
                let t = (qu - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + (w[1].1 - w[0].1) * t;
            }
        }
        CTRL[CTRL.len() - 1].1
    };

    // 1. Twin Harry Bridges Plaza architectural light-beacon towers flanking the central axis
    //    (07_Ferry_Building_San_Francisco_from_Hyatt_Regency_.jpg & 01_Ferry_Building_at_night.jpg),
    //    centered cleanly on the open granite plaza (`v = 58.5 m`: 9.4 m clear of the south boarding
    //    island `v <= 49.1`, and 9.3 m clear of the curved SB Embarcadero curb `v ~ 67.8`).
    for bu in [68.0_f64, 131.2_f64] {
        let p = at_uv(bu, 58.5);
        emit_beacon_tower(&mut m, p[0], p[1], ground_at(p[0], p[1]), yaw_face_ferry);
    }

    // 1b. Two civic plaza pedestrian light standards flanking the central Market St approach on
    //     Harry Bridges Plaza (`u = 86.0 / 119.5, v = 58.5`, clear of walkways, beacons, pylons &
    //     bollards), casting warm ~2600K pools across the granite checkerboard (`corridor7` Pin #4).
    for lu in [86.0_f64, 119.5_f64] {
        let p = at_uv(lu, 58.5);
        emit_plaza_lamp_standard(&mut m, p[0], p[1], ground_at(p[0], p[1]));
    }

    // 2. Tubular steel pedestrian crosswalk guide rails flanking the central Ferry Building crosswalk
    //    (`u = 100.4..101.2`): on Harry Bridges Plaza west of the F-Market tracks (`v = 50.2`) and on
    //    the bayside promenade east of the cycleway (`v = 16.4`, clearing both Ribbon of Light `v = 13.3`
    //    and the bayside cycleway `v = 18.4..23.3`).
    for (u0, v0, u1, v1) in [
        (85.0, 50.2, 93.0, 50.2),
        (108.0, 50.2, 115.5, 50.2),
        (87.0, 16.4, 93.2, 16.4),
        (107.2, 16.4, 113.4, 16.4),
    ] {
        emit_crosswalk_guide_rail(&mut m, at_uv(u0, v0), at_uv(u1, v1), ground_at);
    }

    // 3. Iconic spherical pale granite bollards curving gracefully along Harry Bridges Plaza's
    //    bow-shaped west edge (`2.2 m` inside the SB Embarcadero east curb, leaving the central
    //    Market St crosswalk mouth `u = 93..114` wide open).
    for bu in [48.0, 54.0, 60.0, 66.0, 72.0, 78.0, 84.0, 90.0, 117.0, 123.0, 129.0, 135.0, 141.0, 147.0, 153.0] {
        let bv = sb_center_v(bu) - 7.2;
        let p = at_uv(bu, bv);
        emit_spherical_bollard(&mut m, p[0], p[1], ground_at(p[0], p[1]));
    }

    // 4. Port of San Francisco curved brushed-steel wayfinding pylons flanking the central entrance
    //    forecourt and Harry Bridges Plaza promenade (Ferry_Building_July_2022_4.JPG).
    for (pu, pv, yaw) in [
        (74.8, 10.2, yaw_face_plaza),
        (124.4, 10.2, yaw_face_plaza),
        (83.5, 53.5, yaw_face_ferry),
        (116.5, 53.5, yaw_face_ferry),
    ] {
        let p = at_uv(pu, pv);
        emit_wayfinding_pylon(&mut m, p[0], p[1], ground_at(p[0], p[1]), yaw);
    }

    // 5. Classic Embarcadero cast-iron & warm slatted-wood promenade benches along Harry Bridges Plaza
    //    north/south borders (clear of tracks, beacon towers, and curved west curb bollards) and the
    //    Ferry Building north arcade promenade (03_Embarcadero...jpg & 01_Ferry_Building_at_night.jpg).
    for (bu, bv, yaw) in [
        (44.0, 56.2, yaw_face_ferry),
        (50.5, 56.2, yaw_face_ferry),
        (57.0, 56.2, yaw_face_ferry),
        (142.0, 55.2, yaw_face_ferry),
        (148.5, 55.2, yaw_face_ferry),
        (155.0, 55.2, yaw_face_ferry),
        // North wing Ferry Building promenade benches (south wing already holds the 10 outdoor café patios).
        (18.0, 3.2, yaw_face_plaza),
        (32.0, 3.2, yaw_face_plaza),
        (46.0, 3.2, yaw_face_plaza),
        (60.0, 3.2, yaw_face_plaza),
    ] {
        let p = at_uv(bu, bv);
        emit_slatted_bench(&mut m, p[0], p[1], ground_at(p[0], p[1]), yaw);
    }

    // 6. Flush galvanized steel sidewalk utility access hatches beside the Ribbon of Light
    //    (08_Farmers_Market_at_the_Ferry_Building_20220528_-_.jpg foreground).
    for hu in [24.0, 52.0, 71.5, 130.5, 156.0, 182.0] {
        let p = at_uv(hu, 10.7);
        emit_utility_hatch(&mut m, p[0], p[1], ground_at(p[0], p[1]), yaw_face_ferry);
    }

    // 7. Bayfront Ferry Plaza Pier promenade (`corridor5`, `12_day_bay_mezzanine_cafes.jpg`):
    //    - Orthogonal 4K scored light-grey concrete pier slabs (`v = -47.2..-58.9 m`, flush `+3 mm` over
    //      `bay_deck_y` with SF `sidewalk-scoring-grid-sf` kerb-distance tags so ZERO cobblestones and ZERO
    //      45-degree diagonal lines appear behind the Ferry Building!).
    //    - Weathered sage-teal X-braced steel bayfront quay guardrail along `v = -58.6 m`.
    //    - Slatted waterfront benches (`v = -57.3 m`), flush steel utility hatches (`v = -55.0 m`), and
    //      bay overhang outdoor café dining bays (`v = -49.2 m`, strictly clear of the `v = -53.2 m` walkway!).
    //    Note: Ferry Building west pavilion, wing & clock tower night floodlighting is driven by real 3D
    //    grazing `LM_PROJ` projectors in `eo-render/src/landmarks.rs` (zero floating glare sprites!).
    let bay_y = bay_deck_y.unwrap_or_else(|| {
        let p_mid = at_uv(100.0, -54.0);
        ground_at(p_mid[0], p_mid[1])
    });
    let bay_pitch_m = eo_data::CaStandards::bundled()
        .ok()
        .and_then(|st| st.metric("sidewalk-scoring-grid-sf").ok())
        .unwrap_or(0.9144);
    let bay_strip_w = 4.0 * bay_pitch_m;
    let tag_for_kd = |kd: f64| -> i8 {
        (kd.clamp(0.0, 6.2) * 20.0).round().clamp(18.0, 124.0) as i8
    };
    let bay_base_col: Rgb = [0.76, 0.77, 0.78]; // neutral-cool light concrete (`luma 0.769 > 0.576`)
    let bay_y_slab = bay_y + 0.003;
    let emit_bay_slab_rect = |m: &mut PlazaMeshes, u_start: f64, u_end: f64, v_lo: f64, v_hi: f64| {
        let mut v_cuts = vec![v_lo];
        let mut cv = v_lo + bay_strip_w;
        while cv < v_hi - 0.4 {
            v_cuts.push(cv);
            cv += bay_strip_w;
        }
        v_cuts.push(v_hi);
        let u_step = 4.0_f64;
        let n_u_bay = (((u_end - u_start) / u_step).round() as usize).max(1);
        for ui in 0..n_u_bay {
            let u0 = u_start + ui as f64 * u_step;
            let u1 = (u0 + u_step).min(u_end);
            for (vi_band, vw) in v_cuts.windows(2).enumerate() {
                let (va, vb) = (vw[0], vw[1]);
                let p00 = at_uv(u0, va);
                let p10 = at_uv(u1, va);
                let p11 = at_uv(u1, vb);
                let p01 = at_uv(u0, vb);
                let h = (((ui as i64).wrapping_mul(73_856_093) ^ (vi_band as i64).wrapping_mul(19_349_663)).rem_euclid(19) as f64) / 18.0;
                let k = 0.965 + 0.055 * h;
                let col = [bay_base_col[0] * k, bay_base_col[1] * k, bay_base_col[2] * k];
                let a = [p00[0], bay_y_slab, p00[1]];
                let b = [p10[0], bay_y_slab, p10[1]];
                let c = [p11[0], bay_y_slab, p11[1]];
                let d = [p01[0], bay_y_slab, p01[1]];
                // Ensure +Y upward normal winding.
                let e1 = [b[0] - a[0], b[2] - a[2]];
                let e2 = [d[0] - a[0], d[2] - a[2]];
                let cross_y = e1[1] * e2[0] - e1[0] * e2[1];
                let (kd_a, kd_b) = (tag_for_kd(bay_pitch_m + (vb - va)), tag_for_kd(bay_pitch_m));
                if cross_y >= 0.0 {
                    m.bay_floor.quad(a, b, c, d, col);
                    m.bay_floor_tags.extend_from_slice(&[kd_a, kd_a, kd_b, kd_b]);
                } else {
                    m.bay_floor.quad(d, c, b, a, col);
                    m.bay_floor_tags.extend_from_slice(&[kd_b, kd_b, kd_a, kd_a]);
                }
            }
        }
    };
    // Main 200 m bayfront promenade strictly inside the surveyed `ferryPier` deck (`v = -56.95..-47.18 m`),
    // plus the eastern Ferry Plaza pier plaza apron (`u = 119.5..212.0, v = -94.0..-56.95 m`).
    emit_bay_slab_rect(&mut m, -1.0, 201.0, -56.95, -47.18);
    emit_bay_slab_rect(&mut m, 119.5, 212.0, -94.0, -56.95);

    // Weathered sage-teal X-braced steel bayfront quay guardrail strictly along true surveyed
    // water edges (`v = -56.80 m` inset 0.25 m from the `-57.05 m` quay edge, leaving the
    // `u = 42.8..52.2` gangway and `u >= 117.75` open Ferry Plaza pier apron unobstructed, plus
    // returning eastward along the pier finger's north water edge `(117.75, -57.25) -> (122.2, -94.0)`).
    emit_teal_xbrace_quay_rail(&mut m, at_uv(4.0, -56.80), at_uv(42.2, -56.80), bay_y);
    emit_teal_xbrace_quay_rail(&mut m, at_uv(52.8, -56.80), at_uv(117.4, -56.80), bay_y);
    emit_teal_xbrace_quay_rail(&mut m, at_uv(117.75, -57.25), at_uv(119.25, -69.90), bay_y);
    emit_teal_xbrace_quay_rail(&mut m, at_uv(119.25, -69.90), at_uv(122.20, -94.00), bay_y);

    // Slatted wood-and-steel waterfront benches seated safely on the concrete quay deck
    // (`v = -56.15 m`, clear of the `-56.80 m` teal rail and `-55.2 m` pier walkway, plus
    // open pier-plaza benches at `v = -57.8 m` south of `u = 128`).
    for bu in [18.0_f64, 34.0, 62.0, 78.0, 94.0, 110.0] {
        let p = at_uv(bu, -56.15);
        emit_slatted_bench(&mut m, p[0], p[1], bay_y, yaw_face_plaza);
    }
    for bu in [132.0_f64, 152.0, 172.0] {
        let p = at_uv(bu, -57.8);
        emit_slatted_bench(&mut m, p[0], p[1], bay_y, yaw_face_plaza);
    }

    // Flush galvanized steel pier utility hatches along the bayfront concrete promenade (`v = -53.2 m`).
    for hu in [38.0_f64, 76.0, 114.0, 154.0, 178.0] {
        let p = at_uv(hu, -53.2);
        emit_utility_hatch(&mut m, p[0], p[1], bay_y_slab, yaw_face_ferry);
    }

    // Bay-side overhang outdoor café seating clusters under the cantilevered glass mezzanine (`v = -49.15 m`,
    // strictly clear of the `-51.4 m` overhang walkway and Ferry Building bay wall at `-47.18 m`).
    for (ci, cu) in [32.0_f64, 48.0, 64.0, 80.0, 108.0, 124.0, 140.0, 156.0, 172.0, 184.0].into_iter().enumerate() {
        let p = at_uv(cu, -49.15);
        emit_bay_cafe_group(&mut m, p[0], p[1], bay_y, yaw_face_ferry, ci);
    }

    m.freeze()
}

/// (`--corridor-plaza-arch`) Warm ~2600K Harry Bridges Plaza twin-beacon and civic plaza lamp
/// pools routed through `covered_road: true` (`lt_interior_shop`) so they bypass `sky_lights.wgsl`'s
/// resident-props-tile fallback lamp suppression (`if (lt_props_tile(l.pos)) return;`) and softly
/// illuminate the foreground granite checkerboard at night (`Y ~ 48..65`, `< 0.1%` in daylight,
/// zero extra lights when `--no-corridor-plaza-arch`).
pub fn harry_bridges_plaza_night_pools(base_y: f64) -> Vec<LandmarkLight> {
    if !crate::features::corridor_plaza_arch() {
        return Vec::new();
    }
    let sp = crate::ferry_building::spec();
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_west));
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let mut n = [-u[1], u[0]];
    if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let at_uv = |lu_s: f64, lv_s: f64| -> [f64; 2] {
        let (lu, lv) = (lu_s * s, lv_s * s);
        [nw[0] + u[0] * lu + n[0] * lv, nw[1] + u[1] * lu + n[1] * lv]
    };
    let colour = crate::lights::unit_luminance(0xffb45e);
    let specs: [(f64, f64, f64, f64, f64); 6] = [
        (68.0, 58.5, 7.0, 2_200.0, 20.0),  // North Harry Bridges Plaza twin beacon tower
        (86.0, 58.5, 5.6, 2_200.0, 20.0),  // North civic plaza lamp standard
        (101.2, 54.0, 5.6, 1_900.0, 19.5), // Central Market St crosswalk granite approach
        (105.0, 64.5, 5.6, 2_000.0, 20.0), // Foreground Harry Bridges Plaza granite center
        (119.5, 58.5, 5.6, 2_300.0, 20.0), // South civic plaza lamp standard (`corridor7` Pin #4)
        (131.2, 58.5, 7.0, 2_200.0, 20.0), // South Harry Bridges Plaza twin beacon tower
    ];
    specs
        .into_iter()
        .map(|(pu, pv, h, cd, range)| {
            let p = at_uv(pu, pv);
            let mut l = crate::lights::light(
                [p[0], base_y + h, p[1]],
                [p[0], base_y, p[1]],
                colour,
                cd,
                range,
                82.0_f64.to_radians(),
                0.60,
            );
            l.covered_road = true;
            l
        })
        .collect()
}

/// Pedestrian walkway polylines across the Ferry Building western forecourt promenade, open north
/// and south arcade galleries, central pavilion entrance connectors, and bayfront Ferry Plaza pier
/// walk — strictly clear of the pavilion footprint (`v = 0..8.93 m`), south-wing café patios
/// (`u = 149..191, v = 1.25..3.8 m`), and streetcar tracks so pedestrians populate the entire
/// 200 m waterfront corridor naturally.
pub fn ferry_promenade_walk_paths() -> Vec<(String, Vec<[f64; 2]>)> {
    if !crate::features::corridor_plaza_arch() {
        return Vec::new();
    }
    let sp = crate::ferry_building::spec();
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
    let r = &sp.record;
    let (nw, nb, sw) = (sc(r.north_west), sc(r.north_bay), sc(r.south_west));
    let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
    let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
    let mut n = [-u[1], u[0]];
    if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let at_uv = |lu_s: f64, lv_s: f64| -> [f64; 2] {
        let (lu, lv) = (lu_s * s, lv_s * s);
        [nw[0] + u[0] * lu + n[0] * lv, nw[1] + u[1] * lu + n[1] * lv]
    };
    let line = |u0: f64, v0: f64, u1: f64, v1: f64, step: f64| -> Vec<[f64; 2]> {
        let dist = (u1 - u0).hypot(v1 - v0);
        let n_seg = (dist / step).round().max(1.0) as usize;
        (0..=n_seg)
            .map(|i| {
                let t = i as f64 / n_seg as f64;
                at_uv(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t)
            })
            .collect()
    };

    vec![
        // 1. Main western Ferry Building forecourt promenade (Herb Caen Way / Ribbon of Light, clearing pavilion `pd=8.93 m`).
        ("ferry-promenade-west-outer".into(), line(4.0, 11.4, 197.0, 11.4, 8.0)),
        ("ferry-promenade-west-north".into(), line(6.0, 6.2, 74.0, 6.2, 8.0)),
        ("ferry-promenade-west-south".into(), line(125.0, 6.2, 196.0, 6.2, 8.0)),
        // 2. Open sandstone arcade galleries behind the 22 arches (north & south wings).
        ("ferry-arcade-north".into(), line(6.0, -2.8, 72.0, -2.8, 7.0)),
        ("ferry-arcade-south".into(), line(127.0, -2.8, 195.0, -2.8, 7.0)),
        // 3. Archway cross-connectors linking the open arcade galleries to the forecourt promenade.
        ("ferry-arcade-link-n1".into(), line(24.0, -2.8, 24.0, 11.4, 5.0)),
        ("ferry-arcade-link-n2".into(), line(56.0, -2.8, 56.0, 11.4, 5.0)),
        ("ferry-arcade-link-s1".into(), line(138.0, -2.8, 138.0, 11.4, 5.0)),
        ("ferry-arcade-link-s2".into(), line(174.0, -2.8, 174.0, 11.4, 5.0)),
        // 4. Bayfront Ferry Plaza waterfront promenade (open 10 m deck `v = -47.2..-57.1 m` behind
        //    the Ferry Building, clear of the `-49.73 m` cantilevered mezzanine & `-57.1 m` quay rail).
        ("ferry-bayfront-pier".into(), line(8.0, -53.2, 194.0, -53.2, 9.0)),
        // 5. Harry Bridges Plaza pedestrian promenade spine (`v = 53.0 m`: clear of guide rails at
        //    `v = 50.2`, beacon plinths at `v >= 55.05`, and benches at `v >= 55.2`).
        ("harry-bridges-plaza-spine".into(), line(46.0, 53.0, 154.0, 53.0, 9.0)),
        ("harry-bridges-plaza-cross".into(), line(101.2, 47.0, 101.2, 65.5, 6.0)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corridor_plaza_architecture_grounds_and_kills_cleanly() {
        let _g = crate::plaza::tests::PLAZA_ARCH_SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_corridor_plaza_arch(false);
        let off = build_ferry_corridor(&|_, _| 2.5);
        assert_eq!(off.triangles, 0);
        assert!(off.lights.is_empty());
        assert!(harry_bridges_plaza_night_pools(2.5).is_empty());

        crate::features::set_corridor_plaza_arch(true);
        let on = build_ferry_corridor(&|_, _| 2.5);
        let pools = harry_bridges_plaza_night_pools(2.5);
        crate::features::set_corridor_plaza_arch(false);

        assert_eq!(pools.len(), 6, "expected 6 covered_road Harry Bridges Plaza night pools");
        assert!(pools.iter().all(|l| l.covered_road && l.intensity > 0.0 && l.range_m <= 20.0));

        assert!(on.triangles > 3_000 && on.triangles < 35_000, "unexpected plaza arch tris: {}", on.triangles);
        assert_eq!(on.lights.len(), 6, "expected 4 Harry Bridges Plaza twin beacon lights + 2 civic plaza lamp standards");
        assert!(!on.bay_floor.is_empty() && on.bay_floor.tags.is_some(), "bayfront concrete pier slabs must carry orthogonal SF scoring tags");
        assert!(!on.granite.is_empty() && !on.steel.is_empty() && !on.wood.is_empty() && !on.metal.is_empty() && !on.glass.is_empty());
        // Check vertical grounding: all vertices between y0 - 0.25 and y0 + 12.0 m, and every
        // structural bucket touches grade (zero floating furniture).
        for (label, mesh) in [
            ("bay_floor", &on.bay_floor),
            ("granite", &on.granite),
            ("concrete", &on.concrete),
            ("steel", &on.steel),
            ("wood", &on.wood),
            ("metal", &on.metal),
            ("glass", &on.glass),
        ] {
            for v in mesh.positions.chunks_exact(3) {
                let y = v[1] as f64;
                assert!(y >= 2.5 - 0.25 && y <= 2.5 + 12.0, "plaza arch {label} vertex out of vertical bounds: y={y}");
            }
        }
        assert!(on.granite.min_y <= 2.5, "granite plinths/bollards must anchor into grade");
        assert!(on.steel.min_y <= 2.5, "steel legs/rails/pylons must anchor into grade");
        // Verify zero overlap with streetcar trackbed (v = 38.5..44.2) and south-wing outdoor cafe
        // patios (u = 149..191, v = 1.25..3.8) across all emitted plaza architecture vertices.
        let sp = crate::ferry_building::spec();
        let s = eo_data::groundscale::scale();
        let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];
        let (nw, nb, sw) = (sc(sp.record.north_west), sc(sp.record.north_bay), sc(sp.record.south_west));
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut n = [-u[1], u[0]];
        if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        for mesh in [&on.granite, &on.concrete, &on.steel, &on.wood, &on.metal, &on.glass] {
            for p in mesh.positions.chunks_exact(3) {
                let dx = p[0] as f64 - nw[0];
                let dz = p[2] as f64 - nw[1];
                let lu = (dx * u[0] + dz * u[1]) / s;
                let lv = (dx * n[0] + dz * n[1]) / s;
                assert!(!(lv > 38.5 && lv < 44.2), "plaza arch vertex encroaches on streetcar trackbed: u={lu:.1}, v={lv:.1}");
                assert!(!(lu > 148.0 && lu < 192.0 && lv > 1.0 && lv < 4.5), "plaza arch vertex overlaps south-wing cafe patios: u={lu:.1}, v={lv:.1}");
            }
        }
        eprintln!(
            "corridor-plaza-arch: total={} tris (granite={}, concrete={}, steel={}, wood={}, metal={}, glass={}), lights={}",
            on.triangles,
            on.granite.triangles(),
            on.concrete.triangles(),
            on.steel.triangles(),
            on.wood.triangles(),
            on.metal.triangles(),
            on.glass.triangles(),
            on.lights.len(),
        );
    }
}
