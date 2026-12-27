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

use crate::geometry::{Faces, Frozen, MeshArrays, Rgb, srgb_hex};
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

/// Reusable Port of San Francisco vertical civic light-pole banner standard (`h = 4.92 m`):
/// grounded stepped cast-iron plinth, smooth tapered dark-steel mast, ornamental brushed-metal
/// finial, twin dark-steel horizontal banner arms (`y = 2.60..4.10 m`), and double-sided matte
/// vertical banner (`#d6a424` golden-yellow upper header over `#1b385c` deep maritime navy body
/// with crisp typographic/emblem bars, matching `04_San_Francisco_Ferry_Building_night.jpg`).
pub fn emit_port_banner_pole(
    m: &mut PlazaMeshes,
    cx: f64,
    cz: f64,
    y0: f64,
    u_axis: [f64; 2],
    banner_dir_sign: f64,
    yaw_u: f64,
) {
    let steel_dark: Rgb = [0.11, 0.125, 0.135];
    let metal_trim: Rgb = [0.42, 0.44, 0.46];
    let banner_gold: Rgb = srgb_hex(0xd6a424);
    let banner_navy: Rgb = srgb_hex(0x1b385c);
    let banner_cream: Rgb = srgb_hex(0xe8e5da);

    // 1. Grounded stepped cast-iron plinth & smooth tapered cylindrical dark-steel pole (`-0.04..4.68 m`).
    let pole_prof = [
        [0.145, y0 - 0.04],
        [0.145, y0 + 0.16],
        [0.105, y0 + 0.30],
        [0.088, y0 + 0.88],
        [0.064, y0 + 1.02],
        [0.052, y0 + 4.62],
        [0.072, y0 + 4.68],
    ];
    m.steel.lathe(cx, cz, &pole_prof, 8, steel_dark, None, None);
    let finial_prof = [
        [0.068, y0 + 4.68],
        [0.078, y0 + 4.76],
        [0.050, y0 + 4.83],
        [0.012, y0 + 4.92],
    ];
    m.metal.lathe(cx, cz, &finial_prof, 8, metal_trim, None, None);

    // 2. Upper (`y = 4.10 m`) and lower (`y = 2.60 m`) dark-steel horizontal cantilever banner arms
    //    plus brushed-metal pole clamp collars and outer arm end caps.
    let tip_u = banner_dir_sign * 0.82;
    let tip = [cx + u_axis[0] * tip_u, cz + u_axis[1] * tip_u];
    for arm_y in [2.60_f64, 4.10_f64] {
        m.steel.beam_up([cx, y0 + arm_y, cz], [tip[0], y0 + arm_y, tip[1]], 0.036, 0.036, steel_dark, None);
        m.metal.box_(cx, cz, y0 + arm_y - 0.045, y0 + arm_y + 0.045, 0.072, 0.072, yaw_u, metal_trim, Faces { top: true, bottom: true });
        m.metal.box_(tip[0], tip[1], y0 + arm_y - 0.028, y0 + arm_y + 0.028, 0.024, 0.024, yaw_u, metal_trim, Faces { top: true, bottom: true });
    }

    // 3. Double-sided matte vertical `PORT OF SAN FRANCISCO` banner (`y = 2.62..4.08 m`, width `0.68 m`)
    //    parallel to the Ferry Building facade (`yaw_u`), facing West toward Harry Bridges Plaza & East.
    let mid_u = banner_dir_sign * 0.44;
    let bx = cx + u_axis[0] * mid_u;
    let bz = cz + u_axis[1] * mid_u;
    // Top & bottom dark-steel sleeve hems clasping the banner arms.
    m.steel.box_(bx, bz, y0 + 4.06, y0 + 4.13, 0.345, 0.020, yaw_u, steel_dark, Faces { top: true, bottom: true });
    m.steel.box_(bx, bz, y0 + 2.57, y0 + 2.64, 0.345, 0.020, yaw_u, steel_dark, Faces { top: true, bottom: true });
    // Golden-yellow upper header (`#d6a424`, `3.66..4.06 m`), crisp cream rule (`3.62..3.66 m`),
    // and deep maritime navy-blue lower body (`#1b385c`, `2.64..3.62 m`) on matte dielectric fabric.
    m.concrete.box_(bx, bz, y0 + 3.66, y0 + 4.06, 0.34, 0.012, yaw_u, banner_gold, Faces { top: false, bottom: false });
    m.concrete.box_(bx, bz, y0 + 3.62, y0 + 3.66, 0.34, 0.013, yaw_u, banner_cream, Faces { top: false, bottom: false });
    m.concrete.box_(bx, bz, y0 + 2.64, y0 + 3.62, 0.34, 0.012, yaw_u, banner_navy, Faces { top: false, bottom: false });
    // Subtle proud typographic & civic emblem bands on both faces (`half_z = 0.015 m`, zero z-fighting).
    m.concrete.box_(bx, bz, y0 + 3.84, y0 + 3.94, 0.24, 0.015, yaw_u, banner_navy, Faces { top: false, bottom: false });
    m.concrete.box_(bx, bz, y0 + 3.73, y0 + 3.79, 0.28, 0.015, yaw_u, banner_navy, Faces { top: false, bottom: false });
    m.concrete.box_(bx, bz, y0 + 3.24, y0 + 3.31, 0.22, 0.015, yaw_u, banner_gold, Faces { top: false, bottom: false });
    m.concrete.box_(bx, bz, y0 + 3.04, y0 + 3.10, 0.26, 0.015, yaw_u, banner_cream, Faces { top: false, bottom: false });
    m.concrete.box_(bx, bz, y0 + 2.86, y0 + 2.91, 0.20, 0.015, yaw_u, banner_cream, Faces { top: false, bottom: false });
}

/// Reusable sleek low-profile pedestrian crosswalk curb stanchion (`h = 1.19 m`) with a recessed
/// brushed-aluminum bezel and crisp cool-blue LED indicator lens (`F_GLASS | F_BLEND`) flanking
/// the central pavilion crosswalk edge (`04_San_Francisco_Ferry_Building_night.jpg`).
pub fn emit_crosswalk_curb_stanchion(m: &mut PlazaMeshes, cx: f64, cz: f64, y0: f64, yaw_u: f64) {
    let steel_dark: Rgb = [0.11, 0.125, 0.135];
    let metal_bezel: Rgb = [0.46, 0.48, 0.50];
    let led_blue_core: Rgb = srgb_hex(0x32a8ff);
    let led_blue_glass: Rgb = srgb_hex(0x2898ff);

    let post_prof = [
        [0.105, y0 - 0.04],
        [0.105, y0 + 0.05],
        [0.072, y0 + 0.11],
        [0.062, y0 + 1.14],
    ];
    m.steel.lathe(cx, cz, &post_prof, 8, steel_dark, None, None);
    let cap_prof = [
        [0.066, y0 + 1.14],
        [0.054, y0 + 1.175],
        [0.014, y0 + 1.19],
    ];
    m.metal.lathe(cx, cz, &cap_prof, 8, metal_bezel, None, None);
    // Brushed-aluminum indicator bezel + cool-blue LED accent behind reflective `glass-pane` lens.
    m.metal.box_(cx, cz, y0 + 0.86, y0 + 1.09, 0.074, 0.068, yaw_u, metal_bezel, Faces { top: true, bottom: true });
    m.concrete.box_(cx, cz, y0 + 0.89, y0 + 1.06, 0.056, 0.071, yaw_u, led_blue_core, Faces { top: false, bottom: false });
    m.glass.box_(cx, cz, y0 + 0.885, y0 + 1.065, 0.060, 0.076, yaw_u, led_blue_glass, Faces { top: false, bottom: false });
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
    // x = cx + lx*cos(yaw) - lz*sin(yaw), z = cz + lx*sin(yaw) + lz*cos(yaw).
    let at = |lx: f64, lz: f64| -> [f64; 2] { [cx + lx * cy - lz * sy, cz + lx * sy + lz * cy] };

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

/// Reusable San Francisco bayfront deep maritime pine-teal X-braced steel pier quay guardrail
/// (`1.07 m` CBC 1015.3 height, `#0E2721` deep pine-teal painted iron, `#614445` rubbed bronze top
/// cylindrical handrail, and periodic fluted dome-capped cast-iron bollard stanchions matching
/// `sheet_08` frames `11` & `12`).
pub fn emit_teal_xbrace_quay_rail(m: &mut PlazaMeshes, a: [f64; 2], b: [f64; 2], y0: f64) {
    // Deep maritime pine-teal (`#0E2721..#1A3730` linear, paired with `rough = 0.40, metal = 0.72`
    // in `eo-render/src/landmarks.rs`) + oxidized rubbed bronze top handrail (`#614445`).
    let teal: Rgb = [0.011, 0.036, 0.028];
    let teal_dark: Rgb = [0.008, 0.024, 0.019];
    let bronze_rail: Rgb = [0.138, 0.076, 0.068];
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
        let is_bollard = i == 0 || i == spans || i % 3 == 0;
        if is_bollard {
            // Fluted dome-capped cast-iron bollard stanchion with bronze collar ring (`sheet_08` frame `12`).
            let plinth_prof = [
                [0.145, y0 - 0.04],
                [0.145, y0 + 0.14],
                [0.115, y0 + 0.24],
                [0.095, y0 + 0.30],
                [0.088, y0 + h - 0.05],
                [0.098, y0 + h - 0.02],
            ];
            m.steel.lathe(x, z, &plinth_prof, 8, teal_dark, None, None);
            let collar_prof = [[0.106, y0 + h - 0.02], [0.106, y0 + h + 0.035], [0.096, y0 + h + 0.05]];
            m.metal.lathe(x, z, &collar_prof, 8, bronze_rail, None, None);
            let dome_prof = [
                [0.102, y0 + h + 0.045],
                [0.096, y0 + h + 0.095],
                [0.072, y0 + h + 0.135],
                [0.032, y0 + h + 0.160],
                [0.0, y0 + h + 0.172],
            ];
            m.steel.lathe(x, z, &dome_prof, 8, teal, None, None);
        } else {
            // Intermediate vertical tubular post + bolted base collar.
            m.steel.beam_up([x, y0 - 0.04, z], [x, y0 + h + 0.01, z], 0.068, 0.068, teal, None);
            m.steel.box_(x, z, y0 - 0.02, y0 + 0.035, 0.10, 0.10, yaw, teal_dark, Faces { top: true, bottom: false });
        }
    }
    for seg in pts.windows(2) {
        let (p0, p1) = (seg[0], seg[1]);
        // Rubbed bronze top handrail (`#614445`) riding cleanly atop the deep pine-teal top channel.
        m.metal.beam_up([p0[0], y0 + h + 0.018, p0[2]], [p1[0], y0 + h + 0.018, p1[2]], 0.074, 0.048, bronze_rail, None);
        // Deep pine-teal structural top bar, upper transom rail, and lower sill bar.
        m.steel.beam_up([p0[0], y0 + h - 0.035, p0[2]], [p1[0], y0 + h - 0.035, p1[2]], 0.062, 0.040, teal, None);
        m.steel.beam_up([p0[0], y0 + h - 0.19, p0[2]], [p1[0], y0 + h - 0.19, p1[2]], 0.046, 0.036, teal, None);
        m.steel.beam_up([p0[0], y0 + 0.14, p0[2]], [p1[0], y0 + 0.14, p1[2]], 0.050, 0.040, teal, None);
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

/// Reusable transparent `glass-pane` (`F_GLASS | F_BLEND`) bayfront outdoor patio windbreak screen
/// with dark steel spigot posts and a warm live-edge timber bar ledge (`sheet_08` frame `05`).
pub fn emit_bay_glass_windbreak(m: &mut PlazaMeshes, a: [f64; 2], b: [f64; 2], y0: f64, inward_dir: [f64; 2]) {
    let steel_dark: Rgb = [0.065, 0.072, 0.075];
    let metal_clip: Rgb = [0.38, 0.40, 0.42];
    let wood_bar: Rgb = [0.28, 0.17, 0.095];
    let glass_tint: Rgb = [0.34, 0.42, 0.44];
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dz);
    if len < 1.0 {
        return;
    }
    let h = 1.22;
    let spans = (len / 1.85).round().max(1.0) as usize;
    let yaw = dz.atan2(dx);
    let mut pts = Vec::with_capacity(spans + 1);
    for i in 0..=spans {
        let t = i as f64 / spans as f64;
        let x = a[0] + dx * t;
        let z = a[1] + dz * t;
        pts.push([x, z]);
        // Beefy framed dark-steel end stanchions (`0.068 m`) and intermediate vertical posts (`0.048 m`) + anchor shoe.
        let post_w = if i == 0 || i == spans { 0.068 } else { 0.048 };
        let shoe_w = if i == 0 || i == spans { 0.105 } else { 0.085 };
        m.steel.beam_up([x, y0 - 0.02, z], [x, y0 + h + 0.02, z], post_w, post_w, steel_dark, None);
        m.metal.box_(x, z, y0 - 0.02, y0 + 0.13, shoe_w, shoe_w, yaw, steel_dark, Faces { top: true, bottom: false });
    }
    // Solid continuous dark-steel floor plinth curb (`0.14 m` tall), framed top cap bar, and patio-side timber bar ledge.
    m.steel.beam_up([a[0], y0 + 0.06, a[1]], [b[0], y0 + 0.06, b[1]], 0.105, 0.145, steel_dark, None);
    m.steel.beam_up([a[0], y0 + h + 0.015, a[1]], [b[0], y0 + h + 0.015, b[1]], 0.056, 0.046, steel_dark, None);
    m.metal.beam_up([a[0], y0 + h + 0.042, a[1]], [b[0], y0 + h + 0.042, b[1]], 0.044, 0.016, metal_clip, None);
    let mid_x = 0.5 * (a[0] + b[0]) + inward_dir[0] * 0.18;
    let mid_z = 0.5 * (a[1] + b[1]) + inward_dir[1] * 0.18;
    m.wood.box_(mid_x, mid_z, y0 + 0.93, y0 + 0.99, len * 0.49, 0.16, yaw, wood_bar, Faces { top: true, bottom: true });
    // Transparent tempered safety glass windbreak panes (`F_GLASS | F_BLEND` in `eo-render/src/landmarks.rs`).
    for seg in pts.windows(2) {
        let (p0, p1) = (seg[0], seg[1]);
        let g0 = [p0[0], y0 + 0.13, p0[1]];
        let g1 = [p1[0], y0 + 0.13, p1[1]];
        let g2 = [p1[0], y0 + h - 0.01, p1[1]];
        let g3 = [p0[0], y0 + h - 0.01, p0[1]];
        // Double-sided glass quads so reflections & translucency read cleanly from both walkway & patio sides.
        m.glass.quad(g0, g1, g2, g3, glass_tint);
        m.glass.quad(g3, g2, g1, g0, glass_tint);
    }
}

/// Reusable bold 3D brushed-metal stroke lettering rendered on a horizontal architectural gate fascia.
#[allow(clippy::too_many_arguments)]
fn emit_gate_fascia_text(
    m: &mut PlazaMeshes,
    text: &str,
    origin: [f64; 2],
    right_dir: [f64; 2],
    out_dir: [f64; 2],
    y0: f64,
    run_w: f64,
    lh: f64,
    col: Rgb,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let step = run_w / chars.len() as f64;
    let lw = (step * 0.72).min(lh * 0.78);
    let st = (lw * 0.22).clamp(0.032, 0.052);
    let up_n = [out_dir[0], 0.0, out_dir[1]];
    for (idx, ch) in chars.into_iter().enumerate() {
        if ch == ' ' {
            continue;
        }
        let s_left = -0.5 * run_w + step * (idx as f64 + 0.5) - lw * 0.5;
        let strokes: &[[f64; 4]] = match ch {
            'G' => &[[0.92, 1.0, 0.08, 1.0], [0.08, 1.0, 0.08, 0.0], [0.08, 0.0, 0.92, 0.0], [0.92, 0.0, 0.92, 0.48], [0.50, 0.48, 0.92, 0.48]],
            'A' => &[[0.0, 0.0, 0.5, 1.0], [1.0, 0.0, 0.5, 1.0], [0.22, 0.36, 0.78, 0.36]],
            'T' => &[[0.0, 1.0, 1.0, 1.0], [0.5, 0.0, 0.5, 1.0]],
            'E' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.92, 1.0], [0.05, 0.52, 0.76, 0.52], [0.05, 0.0, 0.92, 0.0]],
            'B' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.80, 1.0], [0.80, 1.0, 0.80, 0.54], [0.05, 0.54, 0.88, 0.54], [0.88, 0.54, 0.88, 0.0], [0.05, 0.0, 0.88, 0.0]],
            'C' => &[[0.92, 1.0, 0.08, 1.0], [0.08, 1.0, 0.08, 0.0], [0.08, 0.0, 0.92, 0.0]],
            'F' => &[[0.05, 0.0, 0.05, 1.0], [0.05, 1.0, 0.92, 1.0], [0.05, 0.52, 0.76, 0.52]],
            _ => &[],
        };
        for &[ax, ay, bx, by] in strokes {
            let sa = s_left + ax * lw;
            let sb = s_left + bx * lw;
            let pa = [origin[0] + right_dir[0] * sa, y0 + ay * lh, origin[1] + right_dir[1] * sa];
            let pb = [origin[0] + right_dir[0] * sb, y0 + by * lh, origin[1] + right_dir[1] * sb];
            m.metal.beam_up(pa, pb, st, 0.045, col, Some(up_n));
        }
    }
}

/// Historic-style arched weathered-granite/bronze Ferry Boarding Gate Pavilion + curved dark-steel
/// ribbed & translucent `glass-pane` barrel-vault boarding canopy (`GATE B` & `GATE G`, matching
/// `sheet_08` frames `06`, `07`, `08`).
#[allow(clippy::too_many_arguments)]
pub fn emit_ferry_gate_arch_pavilion(
    m: &mut PlazaMeshes,
    label: &str,
    center: [f64; 2],
    u_axis: [f64; 2],
    bay_axis: [f64; 2],
    y0: f64,
    yaw: f64,
    canopy_len: f64,
) {
    let plinth_gran: Rgb = [0.16, 0.17, 0.18]; // dark grounded granite base plinth (`m.granite`)
    let ashlar_main: Rgb = [0.38, 0.38, 0.37]; // smooth dressed monolithic Beaux-Arts ashlar stone (`m.concrete`)
    let ashlar_trim: Rgb = [0.46, 0.46, 0.45]; // chamfered water-table collar, pilasters, capital & cornice cap
    let frieze_dark: Rgb = [0.10, 0.095, 0.090]; // rubbed warm bronze-charcoal header fascia recess
    let steel_rib: Rgb = [0.028, 0.048, 0.044]; // deep dark marine steel framing & pier corbels
    let metal_brow: Rgb = [0.54, 0.56, 0.58]; // brushed-aluminum curved brow & fascia trim
    let letter_col: Rgb = [0.84, 0.86, 0.88];
    let glass_roof: Rgb = [0.52, 0.58, 0.56]; // translucent warm-cool skylight glass (`F_GLASS | F_BLEND`)
    let tactile_yel: Rgb = [0.62, 0.42, 0.06]; // non-slip yellow boarding ramp threshold (`sheet_08` #08)

    let pt = |du: f64, db: f64| -> [f64; 2] {
        [center[0] + u_axis[0] * du + bay_axis[0] * db, center[1] + u_axis[1] * du + bay_axis[1] * db]
    };

    // 1. Flanking monolithic Beaux-Arts ashlar granite gatehouse piers (`u = ±2.45 m`, clear `3.8 m` mouth):
    //    dark grounded granite base plinth + chamfered water-table collar + smooth dressed monolithic
    //    shaft with vertical pilaster reveals + classical molded capital collar (zero noisy stacked cobble blocks).
    for sgn in [-1.0_f64, 1.0_f64] {
        let pp = pt(sgn * 2.45, 0.0);
        // Dark granite grounded plinth base (`-0.05..0.48 m`).
        m.granite.box_(pp[0], pp[1], y0 - 0.05, y0 + 0.48, 0.64, 0.94, yaw, plinth_gran, Faces { top: true, bottom: false });
        // Chamfered dressed water-table collar (`0.48..0.64 m`).
        m.concrete.box_(pp[0], pp[1], y0 + 0.48, y0 + 0.64, 0.60, 0.90, yaw, ashlar_trim, Faces { top: true, bottom: false });
        // Monolithic smooth dressed ashlar shaft (`0.64..4.28 m`).
        m.concrete.box_(pp[0], pp[1], y0 + 0.64, y0 + 4.28, 0.54, 0.84, yaw, ashlar_main, Faces { top: true, bottom: false });
        // Crisp classical corner pilaster framing strips on promenade & bay faces (`u ± 0.42 m`).
        for psgn in [-1.0_f64, 1.0_f64] {
            for bsgn in [-1.0_f64, 1.0_f64] {
                let rp = pt(sgn * 2.45 + psgn * 0.42, bsgn * 0.85);
                m.concrete.box_(rp[0], rp[1], y0 + 0.64, y0 + 4.28, 0.08, 0.03, yaw, ashlar_trim, Faces { top: true, bottom: false });
            }
        }
        // Classical molded capital collar (`4.28..4.52 m`).
        m.concrete.box_(pp[0], pp[1], y0 + 4.28, y0 + 4.52, 0.62, 0.92, yaw, ashlar_trim, Faces { top: true, bottom: true });
    }
    // 2. Monolithic dressed classical entablature, recessed dark-bronze signage frieze, molded cornice cap
    //    & sleek cantilevered brushed-aluminum brow canopy (`sheet_08` #06/#07).
    m.concrete.box_(center[0], center[1], y0 + 4.35, y0 + 5.62, 3.12, 0.90, yaw, ashlar_main, Faces { top: true, bottom: true });
    let frieze_p = pt(0.0, -0.92);
    m.steel.box_(frieze_p[0], frieze_p[1], y0 + 4.92, y0 + 5.44, 2.75, 0.04, yaw, frieze_dark, Faces { top: true, bottom: true });
    m.concrete.box_(center[0], center[1], y0 + 5.62, y0 + 5.95, 3.30, 1.04, yaw, ashlar_trim, Faces { top: true, bottom: true });
    // Sleek projecting brushed-aluminum brow canopy on the promenade-facing side (`-bay_axis`).
    let brow_p = pt(0.0, -1.25);
    m.metal.box_(brow_p[0], brow_p[1], y0 + 4.34, y0 + 4.84, 3.06, 0.42, yaw, metal_brow, Faces { top: true, bottom: true });
    // Raised brushed-aluminum `GATE B` / `GATE G` fascia lettering on BOTH promenade (-bay) and bay (+bay) faces!
    // Bay-facing fascia sits cleanly on the upper entablature (`y0 + 4.98..5.54 m`), strictly above the
    // barrel-vault canopy apex (`y0 + 4.40 m`) so 100% of `GATE B` reads unobstructed from SF Bay (`hero1`)!
    let face_o = pt(0.0, -1.70);
    let west_out = [-bay_axis[0], -bay_axis[1]];
    emit_gate_fascia_text(m, label, face_o, u_axis, west_out, y0 + 4.42, 2.35, 0.34, letter_col);
    // Bay-facing recessed dark-bronze signage plaque (`y0 + 4.96..5.54 m`, strictly above canopy apex `4.40 m`)
    // with thin brushed-aluminum trim rails and high-contrast brushed-silver `GATE B` / `GATE G` lettering!
    let bay_frieze = pt(0.0, 0.92);
    m.steel.box_(bay_frieze[0], bay_frieze[1], y0 + 4.96, y0 + 5.54, 2.92, 0.05, yaw, frieze_dark, Faces { top: true, bottom: true });
    m.metal.box_(bay_frieze[0], bay_frieze[1], y0 + 4.92, y0 + 4.96, 2.96, 0.065, yaw, metal_brow, Faces { top: true, bottom: true });
    m.metal.box_(bay_frieze[0], bay_frieze[1], y0 + 5.54, y0 + 5.58, 2.96, 0.065, yaw, metal_brow, Faces { top: true, bottom: true });
    let bay_face_o = pt(0.0, 0.99);
    let bay_u_rev = [-u_axis[0], -u_axis[1]];
    emit_gate_fascia_text(m, label, bay_face_o, bay_u_rev, bay_axis, y0 + 5.08, 2.30, 0.34, [0.88, 0.90, 0.92]);
    // Warm yellow non-slip tactile boarding threshold across the gate mouth (`sheet_08` frame `08`).
    let thr = pt(0.0, 0.6);
    m.concrete.box_(thr[0], thr[1], y0 + 0.004, y0 + 0.020, 1.88, 0.42, yaw, tactile_yel, Faces { top: true, bottom: false });

    // 3. Curved dark-steel ribbed & translucent `glass-pane` barrel-vault boarding canopy extending bayward,
    //    cleanly tied into the rear pier faces via structural steel corbel brackets at `k == 0` (zero column-vs-pier collision!).
    let span_hw = 2.35;
    let eave_y = y0 + 3.55;
    let rise = 0.85;
    let arch_segs = 6usize;
    let rib_count = ((canopy_len / 2.6).round().max(2.0)) as usize;
    let db_start = 0.90;
    let db_end = db_start + canopy_len;
    let mut rib_dbs = Vec::with_capacity(rib_count + 1);
    for k in 0..=rib_count {
        let db = db_start + canopy_len * (k as f64 / rib_count as f64);
        rib_dbs.push(db);
        if k == 0 {
            // Tie the first arch rib directly into the rear face of each stone gatehouse pier via
            // heavy steel wall tie-plates & angled corbel brackets (omitting colliding side posts).
            for sgn in [-1.0_f64, 1.0_f64] {
                let plate = pt(sgn * span_hw, 0.87);
                m.steel.box_(plate[0], plate[1], eave_y - 0.62, eave_y + 0.14, 0.14, 0.05, yaw, steel_rib, Faces { top: true, bottom: true });
                let c_lo = pt(sgn * span_hw, 0.86);
                let c_hi = pt(sgn * span_hw, db_start + 0.45);
                m.steel.beam_up([c_lo[0], eave_y - 0.56, c_lo[1]], [c_hi[0], eave_y, c_hi[1]], 0.10, 0.11, steel_rib, None);
            }
        } else {
            // Free-standing bayward dark-steel side columns supporting ribs `k >= 1`.
            for sgn in [-1.0_f64, 1.0_f64] {
                let cp = pt(sgn * span_hw, db);
                m.steel.beam_up([cp[0], y0 - 0.04, cp[1]], [cp[0], eave_y, cp[1]], 0.11, 0.11, steel_rib, None);
            }
        }
        // Curved barrel-vault arch rib spanning `-span_hw .. +span_hw`.
        for j in 0..arch_segs {
            let t0 = -1.0 + 2.0 * (j as f64 / arch_segs as f64);
            let t1 = -1.0 + 2.0 * ((j + 1) as f64 / arch_segs as f64);
            let p0 = pt(t0 * span_hw, db);
            let p1 = pt(t1 * span_hw, db);
            let y_a = eave_y + rise * (1.0 - t0 * t0);
            let y_b = eave_y + rise * (1.0 - t1 * t1);
            m.steel.beam_up([p0[0], y_a, p0[1]], [p1[0], y_b, p1[1]], 0.10, 0.12, steel_rib, None);
        }
    }
    // Longitudinal eaves & ridge steel purlins.
    for (t_p, sz) in [(-1.0, 0.10), (0.0, 0.11), (1.0, 0.10)] {
        let py = eave_y + rise * (1.0 - t_p * t_p);
        let p0 = pt(t_p * span_hw, db_start);
        let p1 = pt(t_p * span_hw, db_end);
        m.steel.beam_up([p0[0], py, p0[1]], [p1[0], py, p1[1]], sz, sz, steel_rib, None);
    }
    // Curved translucent `glass-pane` canopy roof panels spanning between steel ribs (`F_GLASS | F_BLEND`).
    for w in rib_dbs.windows(2) {
        let (da, db) = (w[0], w[1]);
        for j in 0..arch_segs {
            let t0 = -1.0 + 2.0 * (j as f64 / arch_segs as f64);
            let t1 = -1.0 + 2.0 * ((j + 1) as f64 / arch_segs as f64);
            let ya = eave_y + rise * (1.0 - t0 * t0) + 0.055;
            let yb = eave_y + rise * (1.0 - t1 * t1) + 0.055;
            let q00 = pt(t0 * span_hw, da);
            let q10 = pt(t1 * span_hw, da);
            let q11 = pt(t1 * span_hw, db);
            let q01 = pt(t0 * span_hw, db);
            let v0 = [q00[0], ya, q00[1]];
            let v1 = [q10[0], yb, q10[1]];
            let v2 = [q11[0], yb, q11[1]];
            let v3 = [q01[0], ya, q01[1]];
            m.glass.quad(v0, v1, v2, v3, glass_roof);
            m.glass.quad(v3, v2, v1, v0, glass_roof);
        }
    }
}

/// Modern cantilevered curved dark-steel ribbed & translucent `glass-pane` Ferry Plaza boarding
/// shelter with slatted timber benches & brushed-metal gate fascia (`GATE C`, `GATE E`, `GATE F`,
/// matching `sheet_08` frames `08` & `09`).
#[allow(clippy::too_many_arguments)]
pub fn emit_ferry_gate_cantilever_shelter(
    m: &mut PlazaMeshes,
    label: &str,
    center: [f64; 2],
    u_axis: [f64; 2],
    bay_axis: [f64; 2],
    y0: f64,
    yaw: f64,
    length_m: f64,
    depth_m: f64,
    with_benches: bool,
) {
    let steel_rib: Rgb = [0.032, 0.052, 0.048]; // deep marine charcoal-steel ribs
    let metal_fascia: Rgb = [0.48, 0.50, 0.52]; // brushed aluminum purlins & header band
    let letter_dark: Rgb = [0.06, 0.07, 0.08];
    let glass_roof: Rgb = [0.54, 0.60, 0.58]; // translucent glass skylight (`F_GLASS | F_BLEND`)
    let tactile_yel: Rgb = [0.62, 0.42, 0.06];

    let pt = |du: f64, db: f64| -> [f64; 2] {
        [center[0] + u_axis[0] * du + bay_axis[0] * db, center[1] + u_axis[1] * du + bay_axis[1] * db]
    };

    let bays = ((length_m / 2.6).round().max(2.0)) as usize;
    let half_l = length_m * 0.5;
    let half_d = depth_m * 0.5;
    let col_h = 3.55;
    let roof_segs = 5usize;
    let mut rib_us = Vec::with_capacity(bays + 1);
    for k in 0..=bays {
        let du = -half_l + length_m * (k as f64 / bays as f64);
        rib_us.push(du);
        // Sculpted cantilevered dark-steel column spine along rear-center + diagonal tension strut.
        let c_base = pt(du, -half_d * 0.35);
        let c_top = pt(du, -half_d * 0.35);
        m.steel.beam_up([c_base[0], y0 - 0.04, c_base[1]], [c_top[0], y0 + col_h, c_top[1]], 0.14, 0.16, steel_rib, None);
        m.steel.box_(c_base[0], c_base[1], y0 - 0.02, y0 + 0.14, 0.22, 0.22, yaw, steel_rib, Faces { top: true, bottom: false });
        let brace_top = pt(du, half_d * 0.52);
        m.steel.beam_up([c_base[0], y0 + 2.35, c_base[1]], [brace_top[0], y0 + col_h + 0.42, brace_top[1]], 0.075, 0.075, steel_rib, None);
        // Sweeping curved cantilevered steel roof rib spanning `-half_d .. +half_d`.
        for j in 0..roof_segs {
            let t0 = j as f64 / roof_segs as f64;
            let t1 = (j + 1) as f64 / roof_segs as f64;
            let db0 = -half_d + depth_m * t0;
            let db1 = -half_d + depth_m * t1;
            let y_a = y0 + col_h + 0.58 * (t0 * PI * 0.72).sin();
            let y_b = y0 + col_h + 0.58 * (t1 * PI * 0.72).sin();
            let p0 = pt(du, db0);
            let p1 = pt(du, db1);
            m.steel.beam_up([p0[0], y_a, p0[1]], [p1[0], y_b, p1[1]], 0.11, 0.13, steel_rib, None);
        }
    }
    // Longitudinal brushed-steel roof purlins & outer drip fascia.
    for t_p in [0.0_f64, 0.33, 0.67, 1.0] {
        let db = -half_d + depth_m * t_p;
        let py = y0 + col_h + 0.58 * (t_p * PI * 0.72).sin();
        let p0 = pt(-half_l, db);
        let p1 = pt(half_l, db);
        m.metal.beam_up([p0[0], py, p0[1]], [p1[0], py, p1[1]], 0.065, 0.075, metal_fascia, None);
    }
    // Translucent `glass-pane` curved canopy skylight panels (`F_GLASS | F_BLEND`).
    for w in rib_us.windows(2) {
        let (ua, ub) = (w[0], w[1]);
        for j in 0..roof_segs {
            let t0 = j as f64 / roof_segs as f64;
            let t1 = (j + 1) as f64 / roof_segs as f64;
            let db0 = -half_d + depth_m * t0;
            let db1 = -half_d + depth_m * t1;
            let ya = y0 + col_h + 0.58 * (t0 * PI * 0.72).sin() + 0.06;
            let yb = y0 + col_h + 0.58 * (t1 * PI * 0.72).sin() + 0.06;
            let q00 = pt(ua, db0);
            let q10 = pt(ub, db0);
            let q11 = pt(ub, db1);
            let q01 = pt(ua, db1);
            let v0 = [q00[0], ya, q00[1]];
            let v1 = [q10[0], ya, q10[1]];
            let v2 = [q11[0], yb, q11[1]];
            let v3 = [q01[0], yb, q01[1]];
            m.glass.quad(v0, v1, v2, v3, glass_roof);
            m.glass.quad(v3, v2, v1, v0, glass_roof);
        }
    }
    // Integrated full-span architectural dark bronze-charcoal fascia header band flush along the
    // outer promenade eave (`-half_d`) with crisp top/bottom brushed-metal accent trim rails and
    // raised light brushed-metal `GATE C/E/F` lettering (eliminates the floating tan sign plate).
    let fascia_dark: Rgb = [0.048, 0.042, 0.038];
    let trim_light: Rgb = [0.56, 0.58, 0.60];
    let letter_light: Rgb = [0.78, 0.80, 0.82];
    let f0 = pt(-half_l, -half_d - 0.02);
    let f1 = pt(half_l, -half_d - 0.02);
    let t0 = pt(-half_l - 0.03, -half_d - 0.02);
    let t1 = pt(half_l + 0.03, -half_d - 0.02);
    m.steel.beam_up([f0[0], y0 + col_h - 0.02, f0[1]], [f1[0], y0 + col_h - 0.02, f1[1]], 0.09, 0.28, fascia_dark, None);
    m.metal.beam_up([t0[0], y0 + col_h + 0.134, t0[1]], [t1[0], y0 + col_h + 0.134, t1[1]], 0.11, 0.028, trim_light, None);
    m.metal.beam_up([t0[0], y0 + col_h - 0.174, t0[1]], [t1[0], y0 + col_h - 0.174, t1[1]], 0.11, 0.028, trim_light, None);
    let west_out = [-bay_axis[0], -bay_axis[1]];
    let txt_o = pt(0.0, -half_d - 0.085);
    emit_gate_fascia_text(m, label, txt_o, u_axis, west_out, y0 + col_h - 0.12, 1.80, 0.22, letter_light);
    let _ = letter_dark;
    // Tactile yellow boarding guidance band along bayward edge (aligned cleanly along `u_axis`).
    let yaw_u = u_axis[1].atan2(u_axis[0]);
    let t_p = pt(0.0, half_d * 0.82);
    m.concrete.box_(t_p[0], t_p[1], y0 + 0.004, y0 + 0.018, half_l * 0.90, 0.24, yaw_u, tactile_yel, Faces { top: true, bottom: false });
    if with_benches {
        // Warm slatted timber waiting benches nested cleanly under the cantilevered shelter (`sheet_08` #09).
        let bench_n = ((length_m / 3.6).floor().max(1.0)) as usize;
        for bi in 0..bench_n {
            let bu = -half_l + length_m * ((bi as f64 + 0.5) / bench_n as f64);
            let bp = pt(bu, 0.10);
            emit_slatted_bench(m, bp[0], bp[1], y0, yaw);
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
    let at = |lx: f64, lz: f64| -> [f64; 2] { [cx + lx * cy - lz * sy, cz + lx * sy + lz * cy] };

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
    // Yaw whose local +X runs along `u` (NW -> SW) and +Z runs along `+n` (west toward Harry Bridges Plaza).
    let yaw_u = u[1].atan2(u[0]);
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

    // 2b. Flanking yellow-and-blue `PORT OF SAN FRANCISCO` vertical light-pole banners (`y = 2.6..4.1 m`,
    //     Sheet A-01 / `04_San_Francisco_Ferry_Building_night.jpg`) at `u = 75.5` & `123.7`, `v = 13.8 m`
    //     (cleanly clear of sidewalk travel lanes, Ribbon glass blocks, waste bins & crosswalks).
    for (bu, dir_sgn) in [(75.5_f64, -1.0_f64), (123.7_f64, 1.0_f64)] {
        let p = at_uv(bu, 13.8);
        emit_port_banner_pole(&mut m, p[0], p[1], ground_at(p[0], p[1]), u, dir_sgn, yaw_u);
    }

    // 2c. Four sleek low-profile pedestrian crosswalk curb stanchions with crisp cool-blue LED
    //     indicator lenses flanking the central pavilion crosswalk edges (strictly clear of guide
    //     rail posts, roadway/cycleway, and the `v = 38.5..44.2` streetcar trackbed).
    for (su, sv) in [
        (93.5_f64, 16.65_f64),
        (106.9_f64, 16.65_f64),
        (93.3_f64, 49.95_f64),
        (107.7_f64, 49.95_f64),
    ] {
        let p = at_uv(su, sv);
        emit_crosswalk_curb_stanchion(&mut m, p[0], p[1], ground_at(p[0], p[1]), yaw_u);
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
    let bay_base_col: Rgb = [0.38, 0.37, 0.34]; // natural weathered warm-neutral SF pier concrete (`#a4a29c` sRGB over 4K `concrete_wall_008`)
    let bay_seam_col: Rgb = [0.20, 0.19, 0.165]; // subtle weathered concrete expansion joint tone (`#7c7870` sRGB, zero stark charcoal-black grid)
    let bay_y_slab = bay_y + 0.003;
    let bay_y_seam = bay_y_slab + 0.002;
    let seam_half = 0.019_f64; // refined thin `0.038 m` architectural score seam width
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
        let push_bay_quad = |m: &mut PlazaMeshes, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], col: Rgb, kd_a: i8, kd_b: i8| {
            let e1 = [b[0] - a[0], b[2] - a[2]];
            let e2 = [d[0] - a[0], d[2] - a[2]];
            let cross_y = e1[1] * e2[0] - e1[0] * e2[1];
            if cross_y >= 0.0 {
                m.bay_floor.quad(a, b, c, d, col);
                m.bay_floor_tags.extend_from_slice(&[kd_a, kd_a, kd_b, kd_b]);
            } else {
                m.bay_floor.quad(d, c, b, a, col);
                m.bay_floor_tags.extend_from_slice(&[kd_b, kd_b, kd_a, kd_a]);
            }
        };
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
                let k = 0.955 + 0.090 * h;
                let col = [bay_base_col[0] * k, bay_base_col[1] * k, bay_base_col[2] * k];
                let (kd_a, kd_b) = (tag_for_kd(bay_pitch_m + (vb - va)), tag_for_kd(bay_pitch_m));
                push_bay_quad(
                    m,
                    [p00[0], bay_y_slab, p00[1]],
                    [p10[0], bay_y_slab, p10[1]],
                    [p11[0], bay_y_slab, p11[1]],
                    [p01[0], bay_y_slab, p01[1]],
                    col,
                    kd_a,
                    kd_b,
                );
            }
        }
        // Subtle thin architectural concrete expansion score seams along orthogonal pour bays
        // (`width = 0.038 m`, warm weathered `#7c7870` tone, replacing thick black `wr_joints` grids).
        let seam_kd = tag_for_kd(bay_pitch_m);
        for &vc in &v_cuts[1..v_cuts.len().saturating_sub(1)] {
            let p00 = at_uv(u_start, vc - seam_half);
            let p10 = at_uv(u_end, vc - seam_half);
            let p11 = at_uv(u_end, vc + seam_half);
            let p01 = at_uv(u_start, vc + seam_half);
            push_bay_quad(
                m,
                [p00[0], bay_y_seam, p00[1]],
                [p10[0], bay_y_seam, p10[1]],
                [p11[0], bay_y_seam, p11[1]],
                [p01[0], bay_y_seam, p01[1]],
                bay_seam_col,
                seam_kd,
                seam_kd,
            );
        }
        for ui in 1..n_u_bay {
            let uc = u_start + ui as f64 * u_step;
            if uc >= u_end - 0.25 {
                break;
            }
            let p00 = at_uv(uc - seam_half, v_lo);
            let p10 = at_uv(uc + seam_half, v_lo);
            let p11 = at_uv(uc + seam_half, v_hi);
            let p01 = at_uv(uc - seam_half, v_hi);
            push_bay_quad(
                m,
                [p00[0], bay_y_seam, p00[1]],
                [p10[0], bay_y_seam, p10[1]],
                [p11[0], bay_y_seam, p11[1]],
                [p01[0], bay_y_seam, p01[1]],
                bay_seam_col,
                seam_kd,
                seam_kd,
            );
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
    // (`v = -56.15 m`, clear of the `-56.80 m` pine-teal rail and `-53.2 m` pier walkway, plus
    // open pier-plaza benches at `v = -57.8 m` south of `u = 128`, clear of GATE E at `u = 166`).
    for bu in [18.0_f64, 34.0, 62.0, 78.0, 94.0, 110.0] {
        let p = at_uv(bu, -56.15);
        emit_slatted_bench(&mut m, p[0], p[1], bay_y, yaw_face_plaza);
    }
    for bu in [132.0_f64, 152.0, 178.0] {
        let p = at_uv(bu, -57.8);
        emit_slatted_bench(&mut m, p[0], p[1], bay_y, yaw_face_plaza);
    }

    // Flush galvanized steel pier utility hatches along the bayfront concrete promenade (`v = -53.2 m`).
    for hu in [38.0_f64, 76.0, 114.0, 154.0, 178.0] {
        let p = at_uv(hu, -53.2);
        emit_utility_hatch(&mut m, p[0], p[1], bay_y_slab, yaw_face_ferry);
    }

    // Bay-side overhang outdoor café seating clusters under the cantilevered glass mezzanine (`v = -49.15 m`):
    // strictly coordinated with Lane A (`ferryBayPatio-v1.glb` at `u = 42, 62, 128, 148, 168`, `v = -48.2 m`)
    // and the 3 open East Great Nave portals (`u = 86.99, 95.91, 104.84`), keeping >= 9 m clear of both!
    for (ci, cu) in [22.0_f64, 76.0, 114.0, 184.0].into_iter().enumerate() {
        let p = at_uv(cu, -49.15);
        emit_bay_cafe_group(&mut m, p[0], p[1], bay_y, yaw_face_ferry, ci);
    }

    // Transparent `glass-pane` (`F_GLASS | F_BLEND`) bayfront outdoor patio windbreak screens + live-edge
    // timber bar ledges along `v = -50.85 m` (`sheet_08` frame `05`): cleanly framing every waterfront
    // seating bay (including Lane A's hero patios at `42, 62, 128, 148, 168`) while staying 2.65 m clear
    // of `v = -48.2 m`, 2.35 m clear of the `-53.2 m` walkway, and wide open across the 3 central portals.
    for (wu0, wu1) in [
        (16.5_f64, 27.5_f64),
        (37.5, 46.5),
        (57.5, 66.5),
        (71.5, 80.5),
        (109.5, 118.5),
        (123.5, 132.5),
        (143.5, 152.5),
        (163.5, 172.5),
        (179.5, 188.5),
    ] {
        emit_bay_glass_windbreak(&mut m, at_uv(wu0, -50.85), at_uv(wu1, -50.85), bay_y, n);
    }

    // 8. Architectural San Francisco Ferry Boarding Gate Canopies (`GATE B`, `GATE C`, `GATE E`,
    //    `GATE F`, `GATE G` — `sheet_08` frames `06`–`09`), anchored strictly on surveyed solid
    //    `ferryPier` concrete deck (zero water overhang, zero building overlap, zero sightline block).
    //    Note: `MeshArrays::box_` maps local +X -> `(cos(yaw), sin(yaw))`, so `yaw_u` aligns EVERY pier,
    //    entablature & fascia box orthogonally with `u` & `bay_axis` (never `yaw_face_ferry`, which is skewed 107°!).
    let bay_axis = [-n[0], -n[1]];
    // GATE B: historic arched gatehouse + curved steel/glass boarding canopy on surveyed north finger (`u = 42.9..52.2`).
    emit_ferry_gate_arch_pavilion(&mut m, "GATE B", at_uv(47.5, -59.2), u, bay_axis, bay_y, yaw_u, 8.2);
    // GATE C: cantilevered curved steel/glass boarding shelter on surveyed north pier apron (`u = -9.5..-1.2`).
    emit_ferry_gate_cantilever_shelter(&mut m, "GATE C", at_uv(-5.4, -60.6), u, bay_axis, bay_y, yaw_u, 6.2, 4.2, true);
    // GATE E: cantilevered curved steel/glass Ferry Plaza shelter & timber waiting benches (`corridor5` right midground!).
    emit_ferry_gate_cantilever_shelter(&mut m, "GATE E", at_uv(166.0, -63.0), u, bay_axis, bay_y, yaw_u, 10.4, 4.4, true);
    // GATE F: cantilevered curved steel/glass boarding canopy on South Ferry Plaza pier.
    emit_ferry_gate_cantilever_shelter(&mut m, "GATE F", at_uv(186.0, -66.5), u, bay_axis, bay_y, yaw_u, 8.2, 4.4, false);
    // GATE G: historic arched weathered-granite/bronze terminal pavilion + curved boarding canopy (`sheet_08` #07).
    emit_ferry_gate_arch_pavilion(&mut m, "GATE G", at_uv(166.0, -81.0), u, bay_axis, bay_y, yaw_u, 7.8);

    m.freeze()
}

/// (`--corridor-plaza-arch`) Warm ~2700K bayfront Ferry Plaza pier, cantilevered patio overhang &
/// Ferry Boarding Gate canopy night practical pools (`covered_road: true` -> `lt_interior_shop` so
/// they illuminate the Bayfront pier warmly at night inside resident props tiles; OFF emits 0 lights).
pub fn bayfront_pier_night_pools(base_y: f64) -> Vec<LandmarkLight> {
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
    let colour = crate::lights::unit_luminance(0xffba68); // authentic ~2700K warm waterfront luminaire
    let specs: [(f64, f64, f64, f64, f64); 12] = [
        // 6 bayfront mezzanine overhang & glass-windbreak patio warm night pools (`v = -50.5 m`).
        (22.0, -50.5, 4.6, 1_650.0, 18.0),
        (52.0, -50.5, 4.6, 1_650.0, 18.0),
        (86.0, -50.5, 4.6, 1_750.0, 18.5),
        (114.0, -50.5, 4.6, 1_750.0, 18.5),
        (148.0, -50.5, 4.6, 1_650.0, 18.0),
        (178.0, -50.5, 4.6, 1_650.0, 18.0),
        // 5 Ferry Boarding Gate under-canopy warm night pools (`GATE B`, `C`, `E`, `F`, `G`).
        // Gate B elevated (`6.1 m`) bayward of the pavilion aiming cleanly back onto the dark-bronze `GATE B` fascia & ashlar piers!
        (47.5, -63.4, 6.1, 2_350.0, 20.0),
        (-5.4, -60.6, 3.8, 1_900.0, 18.0),
        (166.0, -63.0, 3.8, 2_150.0, 19.5),
        (186.0, -66.5, 3.8, 2_050.0, 19.0),
        (166.0, -83.5, 5.2, 2_150.0, 19.5),
        // Open South Ferry Plaza pier promenade pool bridging the central-south bayfront plaza.
        (144.0, -56.5, 5.4, 1_850.0, 20.0),
    ];
    let lights: Vec<LandmarkLight> = specs
        .into_iter()
        .map(|(pu, pv, h, cd, range)| {
            let p = at_uv(pu, pv);
            let is_gate_b = (pu - 47.5).abs() < 0.5;
            let aim = if is_gate_b { at_uv(pu, -59.2) } else { p };
            let aim_y = if is_gate_b { base_y + 3.2 } else { base_y };
            let cone = if is_gate_b { 112.0_f64.to_radians() } else { 82.0_f64.to_radians() };
            let mut l = crate::lights::light(
                [p[0], base_y + h, p[1]],
                [aim[0], aim_y, aim[1]],
                colour,
                cd,
                range,
                cone,
                0.60,
            );
            l.covered_road = true;
            l
        })
        .collect();
    crate::night_balance::hold(lights, crate::night_balance::Kind::Canopy)
}

/// (`--corridor-plaza-arch`) Warm `2700K` golden-amber Harry Bridges Plaza twin-beacon, civic plaza
/// lamp, and pavilion crosswalk-mouth apron pools routed through `covered_road: true`
/// (`lt_interior_shop`) so they bypass `sky_lights.wgsl`'s resident-props-tile fallback lamp
/// suppression (`if (lt_props_tile(l.pos)) return;`) and illuminate the entire granite checkerboard
/// and Ferry Building west sidewalk apron richly golden at night (Sheet A-01 target `Y = 97..133`,
/// `R/G = 1.25, B/G = 0.66`, `< 0.1%` in daylight, zero extra lights when `--no-corridor-plaza-arch`).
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
    let colour = crate::lights::unit_luminance(0xffbb5c);
    let specs: [(f64, f64, f64, f64, f64); 10] = [
        (68.0, 56.5, 8.6, 12_500.0, 30.0),  // North Harry Bridges Plaza twin beacon tower
        (86.0, 56.5, 8.2, 12_500.0, 30.0),  // North civic plaza lamp standard
        (100.0, 52.0, 8.2, 13_500.0, 30.0), // Central Market St crosswalk granite approach
        (100.0, 67.5, 8.4, 13_500.0, 30.0), // Foreground Harry Bridges Plaza granite center
        (119.5, 56.5, 8.2, 13_000.0, 30.0), // South civic plaza lamp standard (`corridor7` Pin #4)
        (131.2, 56.5, 8.6, 12_500.0, 30.0), // South Harry Bridges Plaza twin beacon tower
        (85.0, 36.0, 8.4, 11_500.0, 28.0),  // North Embarcadero roadway & crosswalk warm golden wash
        (114.5, 36.0, 8.4, 11_500.0, 28.0), // South Embarcadero roadway & crosswalk warm golden wash
        (86.0, 20.0, 7.6, 9_500.0, 26.0),   // North pavilion crosswalk-mouth & west sidewalk apron
        (113.5, 20.0, 7.6, 9_500.0, 26.0),  // South pavilion crosswalk-mouth & west sidewalk apron
    ];
    let lights: Vec<LandmarkLight> = specs
        .into_iter()
        .map(|(pu, pv, h, cd, range)| {
            let p = at_uv(pu, pv);
            let mut l = crate::lights::light(
                [p[0], base_y + h, p[1]],
                [p[0], base_y, p[1]],
                colour,
                cd,
                range,
                104.0_f64.to_radians(),
                0.65,
            );
            l.covered_road = true;
            l
        })
        .collect();
    crate::night_balance::hold(lights, crate::night_balance::Kind::Plaza)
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
        assert!(bayfront_pier_night_pools(2.5).is_empty());

        crate::features::set_corridor_plaza_arch(true);
        let on = build_ferry_corridor(&|_, _| 2.5);
        let pools = harry_bridges_plaza_night_pools(2.5);
        let bay_pools = bayfront_pier_night_pools(2.5);
        crate::features::set_corridor_plaza_arch(false);

        assert_eq!(pools.len(), 10, "expected 10 covered_road 2700K Harry Bridges Plaza, crosswalk & pavilion apron night pools");
        let min_plaza_int = (9_000.0 * eo_sky::night::lamp_units_per_lux()) as f32;
        assert!(pools.iter().all(|l| l.covered_road && l.intensity >= min_plaza_int && l.range_m <= 30.5));
        assert_eq!(bay_pools.len(), 12, "expected 12 covered_road 2700K bayfront pier & gate night pools");
        assert!(bay_pools.iter().all(|l| l.covered_road && l.intensity > 0.0 && l.range_m <= 20.0));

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
                // Coordinate strictly with Lane A (`ferryBayPatio-v1.glb` at `u = 42, 62, 128, 148, 168`, `v = -48.2 m`)
                // and Lane A (`ferryBronzePlaque-v1.glb` at `u = 90.0, 110.8`, `v = +2.35 m`): zero footprint overlap!
                for patio_u in [42.0_f64, 62.0, 128.0, 148.0, 168.0] {
                    assert!(
                        !((lu - patio_u).abs() < 4.5 && lv > -50.2 && lv < -46.8),
                        "plaza arch vertex overlaps Lane A ferryBayPatio-v1.glb at u={patio_u}: u={lu:.1}, v={lv:.1}"
                    );
                }
                for plaque_u in [90.0_f64, 110.8] {
                    assert!(
                        !((lu - plaque_u).hypot(lv - 2.35) < 2.2),
                        "plaza arch vertex overlaps Lane A ferryBronzePlaque-v1.glb at u={plaque_u}: u={lu:.1}, v={lv:.1}"
                    );
                }
                for plaque_u in [85.77_f64, 113.47] {
                    assert!(
                        !((lu - plaque_u).hypot(lv - 9.92) < 2.0),
                        "plaza arch vertex overlaps Sheet A-01 P2/P5 bronze plaque at u={plaque_u}: u={lu:.1}, v={lv:.1}"
                    );
                }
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
