//! Reusable single-track sections. Local +Z follows the track, Y=0 is top of
//! rail. The host stretches Z only. A platform is on +X unless mirrored.
//!
//! The gauge, rail section, platform gap, heights, warning width and track
//! wall match eo-landmarks' sf-subway-dimensions.json and subway_deck.rs.
//! Caltrain clearances: https://www.caltrain.com/media/36343/download (SD-2001)
//! and https://www.caltrain.com/media/36353/download (fig. 3-2). The 16 ft
//! half-island width there is also our *inferred* standard bay width elsewhere.
//! These are representative sections, not surveys of individual interiors.
//! The arched segmental lining follows https://www.sfmta.com/central-subway-tunneling.
//! Fixture, lighting, arch and furniture dimensions are artistic approximations.

use crate::vehicles::{CookedBody, pack_normal};
use crate::{AgentMaterial, AgentVertex, hex_linear, tag};
use glam::Vec3;
use std::f32::consts::PI;

pub(crate) mod central;
pub(crate) mod entrance;
pub mod gantry;
pub(crate) mod mission;

pub const LENGTH: f32 = 8.0;
const WALL: f32 = 2.3;
const HEIGHT: f32 = 5.1;
pub const WARNING: f32 = 0.6096;
const WIDTH: f32 = 4.8768;
const HEAD: f32 = 0.07;
const BED: f32 = -0.20;
const OPEN_DRAIN: f32 = 0.04;
/// Top of rail relative to the adjoining ground. The visible toe of
/// the ballast meets grade. The full ballast depth continues below it.
pub const CALTRAIN_RAIL_HEIGHT: f32 = 0.40;
pub const OPEN_RAIL_HEIGHT: f32 = OPEN_DRAIN - BED;
const TIE_LENGTH: f32 = 2.5146;
const TIES_PER_BAY: usize = 13;
const STONE_LEVEL: f32 = -0.27;

/// Horizontal distance to the boarding edge, height and width, in metres.
pub fn platform(bart: bool, caltrain: bool) -> [f32; 3] {
    if caltrain {
        [1.6256, 0.2032, WIDTH]
    } else if bart {
        [3.2004 * 0.5 + 0.05, 0.9906, WIDTH]
    } else {
        [2.69 * 0.5 + 0.05, 0.8636, WIDTH]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Finish {
    Invert,
    Concrete,
    Terrazzo,
    Tile,
    Steel,
    Oxide,
    Rail,
    Dark,
    Warning,
    Band,
    Light,
    Display,
    Ballast,
    Paver,
    Brick,
    Soffit,
    Bottle,
    Patina,
    Ceramic,
    Conduit,
    Wayfinding,
    Call,
    Amber,
    Perforated,
    Frost,
    Exit,
    Departure,
    StationMap,
}
use Finish::*;

impl Finish {
    // params.w is the rail shader's surface family. Opaque dielectric trim
    // and luminous diffusers retain their own colours and smoothness.
    fn material(self, bart: bool) -> AgentMaterial {
        let (hex, rough, metal, family) = match self {
            Invert => ("504945", 0.89, 0.0, 1.0),
            Concrete => ("96928a", 0.76, 0.0, 1.0),
            Terrazzo => ("ada79d", 0.38, 0.0, 2.0),
            Tile => ("dad6c9", 0.26, 0.0, 2.0),
            Steel => ("b4b9b9", 0.32, 0.86, 3.0),
            Oxide => ("735744", 0.74, 0.12, 3.0),
            Rail => ("c3c4c7", 0.22, 0.94, 3.0),
            Dark => ("24282c", 0.56, 0.22, 0.0),
            Warning => ("f0b829", 0.63, 0.0, 4.0),
            Band => (if bart { "116b9e" } else { "b83129" }, 0.34, 0.06, 0.0),
            Light => ("fff8ed", 0.28, 0.0, 0.0),
            Display => ("141b20", 0.28, 0.0, 5.0),
            Ballast => ("6c6863", 0.91, 0.0, 8.0),
            Paver => ("a56c50", 0.32, 0.0, 9.0),
            Brick => ("995944", 0.58, 0.0, 1.0),
            Soffit => ("e1dcd0", 0.44, 0.05, 3.0),
            Bottle => ("649e9b", 0.10, 0.0, 0.0),
            Patina => ("73a39c", 0.35, 0.24, 3.0),
            Ceramic => ("e4a55b", 0.24, 0.0, 2.0),
            Conduit => ("545559", 0.46, 0.64, 3.0),
            Wayfinding => ("122637", 0.29, 0.10, 5.0),
            Call => ("b63822", 0.42, 0.06, 3.0),
            Amber => ("edb547", 0.3, 0.02, 0.0),
            Perforated => ("ebe4d6", 0.43, 0.12, 14.0),
            Frost => ("a5c9c5", 0.25, 0.035, 2.0),
            Exit => ("137b57", 0.26, 0.0, 0.0),
            Departure => ("101822", 0.25, 0.0, 18.0),
            StationMap => ("243748", 0.19, 0.0, 19.0),
        };
        let [r, g, b] = hex_linear(hex);
        AgentMaterial {
            base: [r, g, b, if self == Bottle { 0.32 } else { 1.0 }],
            flags: if self == Bottle {
                crate::F_GLASS | crate::F_THIN_GLASS | crate::F_BLEND
            } else {
                0
            },
            thin_absorption: if self == Bottle { 0.18 } else { 0. },
            params: [rough, metal, 0.0, family],
            emissive: match self {
                Light => [5.1, 4.8, 4.4, 0.],
                Amber => [1.9, 0.74, 0.12, 0.],
                Exit => [0.025, 0.62, 0.275, 0.],
                _ => [0.; 4],
            },
            layer: -1,
            ..Default::default()
        }
    }
}

#[derive(Default)]
struct Section(CookedBody);

impl Section {
    fn face(&mut self, finish: Finish, corners: [Vec3; 4]) {
        let [a, b, _, d] = corners;
        let normal = pack_normal((b - a).cross(d - a));
        let first = self.0.vertices.len() as u32;
        for (pos, uv) in corners
            .into_iter()
            .zip([[0, 65535], [65535, 65535], [65535, 0], [0, 0]])
        {
            self.0.vertices.push(AgentVertex {
                pos: pos.to_array(),
                normal,
                tag: tag(finish as u32, 0),
                uv,
                ..Default::default()
            });
        }
        self.0
            .opaque
            .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
    }

    fn rect(&mut self, finish: Finish, center: Vec3, along: Vec3, up: Vec3) {
        let p = center - (along + up) * 0.5;
        self.face(finish, [p, p + along, p + along + up, p + up]);
    }

    // Continuous extrusions meet the next instance without coincident end caps.
    fn block(&mut self, f: Finish, xyz: [f32; 3], size: [f32; 3]) {
        let center = Vec3::from(xyz);
        let [x, y, z] = [Vec3::X * size[0], Vec3::Y * size[1], Vec3::Z * size[2]];
        for s in [-1., 1.] {
            self.rect(f, center + x * (s * 0.5), y, z * s);
            self.rect(f, center + y * (s * 0.5), z, x * s);
            if size[2] != LENGTH {
                self.rect(f, center + z * (s * 0.5), x * s, y);
            }
        }
    }

    fn run(&mut self, f: Finish, x: f32, y: f32, width: f32, height: f32) {
        self.block(f, [x, y, 0.], [width, height, LENGTH]);
    }

    /// Four sides of a diagonal brace with its ends housed in the frame.
    fn brace(&mut self, f: Finish, a: Vec3, b: Vec3, thickness: f32, depth: f32) {
        let d = b - a;
        let n = Vec3::Z.cross(d).normalize() * thickness;
        let z = Vec3::Z * depth;
        let mid = (a + b) * 0.5;
        for side in [-1., 1.] {
            self.rect(f, mid + n * (side * 0.5), z * side, d);
            self.rect(f, mid + z * (side * 0.5), d, n * side);
        }
    }

    fn finish(mut self, bart: bool, positive_x: bool) -> CookedBody {
        let b = &mut self.0;
        let central = b
            .vertices
            .iter()
            .any(|v| (v.tag & 0xffff) >= Perforated as u32);
        for f in [
            Invert, Concrete, Terrazzo, Tile, Steel, Oxide, Rail, Dark, Warning, Band, Light,
            Display, Ballast, Paver, Brick, Soffit, Bottle, Patina, Ceramic, Conduit, Wayfinding,
            Call, Amber, Perforated, Frost, Exit, Departure, StationMap,
        ] {
            if !central && f == Perforated {
                break;
            }
            b.materials.push(f.material(bart));
            b.material_names.push(
                match f {
                    Invert | Concrete => "rail:concrete",
                    Terrazzo | Tile => "rail:stone",
                    Steel | Rail | Oxide => "rail:steel",
                    Dark => "rail:trim",
                    Band => "rail:enamel",
                    Warning => "rail:tactile",
                    Light => "rail:diffuser",
                    Display => "rail:display",
                    Ballast => "rail:ballast",
                    Paver => "rail:herringbone",
                    Brick => "rail:brick",
                    Soffit => "rail:soffit",
                    Bottle => "rail:shelter-glass",
                    Patina => "rail:shelter-frame",
                    Ceramic => "rail:glazed-tile",
                    Conduit => "rail:conduit",
                    Wayfinding => "rail:wayfinding",
                    Call => "rail:call-box",
                    Amber => "rail:indicator",
                    Perforated => "rail:acoustic-panel",
                    Frost => "rail:opal-glass",
                    Exit => "rail:exit",
                    Departure => "rail:departure",
                    StationMap => "rail:system-map",
                }
                .into(),
            );
        }
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for v in &mut b.vertices {
            if !positive_x {
                v.pos[0] *= -1.;
                v.normal[0] *= -1;
                v.uv[0] = u16::MAX - v.uv[0];
            }
            lo = lo.min(v.pos.into());
            hi = hi.max(v.pos.into());
        }
        if !positive_x {
            for tri in b.opaque.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
        }
        b.min = lo.to_array();
        b.max = hi.to_array();
        b.triangles = b.opaque.len() as u32 / 3;
        self.0
    }
}

// Caltrain Design Criteria, 1 Jan 2026, Track pp. 2-3, 2-7 and 2-8:
// https://www.caltrain.com/media/36353/download. Mainline concrete ties
// are 8 ft 3 in to 8 ft 6 in long on 24 in centres, on angular 4A stone.
// Thirteen bays of that pitch fit the nominal 8 m mesh to within 1%.
// Visible shoulder slope, tie haunches and spring clips are inferred.
// 136 RE head, base and full height from Harmer Steel, I–20, section 13625:
// https://www.harmersteel.com/v2/wp-content/themes/kayjayone/catalog/25.pdf
fn ballasted_track(s: &mut Section) {
    const INCH: f32 = 0.0254;
    let head = 2.9375 * INCH;
    let base = 6. * INCH;
    let height = 7.3125 * INCH;
    let pad = -BED - height;
    let half = TIE_LENGTH * 0.5;
    let shoulder = half + 0.14;
    let toe = platform(false, true)[0];
    s.rect(
        Ballast,
        Vec3::Y * STONE_LEVEL,
        Vec3::Z * LENGTH,
        Vec3::X * (2. * shoulder),
    );
    for side in [-1., 1.] {
        let a = Vec3::new(shoulder * side, STONE_LEVEL, 0.);
        let b = Vec3::new(toe * side, -CALTRAIN_RAIL_HEIGHT, 0.);
        s.rect(Ballast, (a + b) * 0.5, Vec3::Z * (side * LENGTH), b - a);
    }
    for i in 0..TIES_PER_BAY {
        let z = LENGTH * ((i as f32 + 0.5) / TIES_PER_BAY as f32 - 0.5);
        // Exposed upper part of a prestressed concrete sleeper. The
        // broad seats fall towards a recessed centre between the rails.
        let profile = [
            (-half, BED),
            (-0.51, BED),
            (-0.32, BED - 0.031),
            (0.32, BED - 0.031),
            (0.51, BED),
            (half, BED),
        ];
        for w in profile.windows(2) {
            let [(x, y), (u, v)] = [w[0], w[1]];
            let a = Vec3::new(x, y, z);
            let b = Vec3::new(u, v, z);
            s.rect(Concrete, (a + b) * 0.5, Vec3::Z * 0.23, b - a);
            for side in [-1., 1.] {
                let at = |x, y| Vec3::new(x, y, z + side * 0.115);
                let mut face = [at(x, STONE_LEVEL), at(u, STONE_LEVEL), at(u, v), at(x, y)];
                if side < 0. {
                    face.reverse();
                }
                s.face(Concrete, face);
            }
        }
        for side in [-1., 1.] {
            s.rect(
                Concrete,
                Vec3::new(half * side, (BED + STONE_LEVEL) * 0.5, z),
                Vec3::Y * (BED - STONE_LEVEL),
                Vec3::Z * (side * 0.23),
            );
        }
    }
    for side in [-1., 1.] {
        let x = side * (1.435 + head) * 0.5;
        // Web and foot oxidise. Only the running band is polished.
        s.run(Oxide, x, -height + 0.011, base, 0.022);
        s.run(
            Oxide,
            x,
            (-height + 0.022 - 0.045) * 0.5,
            0.01905,
            height - 0.022 - 0.045,
        );
        s.run(Oxide, x, -0.027, head, 0.036);
        s.rect(
            Rail,
            Vec3::new(x, 0., 0.),
            Vec3::Z * LENGTH,
            Vec3::X * (head - 0.016),
        );
        for flank in [-1., 1.] {
            let a = Vec3::new(x + (head * 0.5 - 0.008) * flank, 0., 0.);
            let b = Vec3::new(x + head * 0.5 * flank, -0.009, 0.);
            s.rect(Rail, (a + b) * 0.5, Vec3::Z * (flank * LENGTH), b - a);
        }
        for i in 0..TIES_PER_BAY {
            let z = LENGTH * ((i as f32 + 0.5) / TIES_PER_BAY as f32 - 0.5);
            s.block(Dark, [x, BED + pad * 0.5, z], [base + 0.008, pad, 0.195]);
            for flank in [-1., 1.] {
                // Cast shoulder, two spring legs and the toe bearing on
                // the foot, visible from either side of each rail seat.
                s.block(
                    Steel,
                    [x + flank * 0.109, BED + 0.028, z],
                    [0.055, 0.056, 0.113],
                );
                for offset in [-0.034, 0.034] {
                    s.block(
                        Oxide,
                        [x + flank * 0.085, BED + 0.064, z + offset],
                        [0.069, 0.016, 0.017],
                    );
                }
                let top = BED + 0.056;
                let bottom = -height + 0.022;
                s.block(
                    Dark,
                    [x + flank * 0.061, (top + bottom) * 0.5, z],
                    [0.023, top - bottom, 0.087],
                );
            }
        }
    }
}

// Rail profile matches the direct fixation track at Embarcadero, including
// the width of the head outside the gauge faces. Keep a drainage channel
// between the two fastener beds through the station.
fn direct_track(s: &mut Section, bart: bool, enclosed: bool) {
    let gauge = if bart { 1.6764 } else { 1.435 };
    let half = if enclosed { WALL } else { 1.38 };
    let trench = if enclosed { 0.20 } else { OPEN_DRAIN };
    s.run(Invert, 0., BED - trench - 0.13, half * 2., 0.26);
    for sign in [-1., 1.] {
        let x = sign * 0.5 * (gauge + HEAD);
        s.run(
            Invert,
            sign * (half + 0.42) * 0.5,
            BED - trench * 0.5,
            half - 0.42,
            trench,
        );
        s.run(Oxide, x, -0.157, 0.145, 0.026);
        s.run(Oxide, x, -0.094, 0.02, 0.10);
        // Traffic burnishes the head. Keep the visible web and gauge
        // shoulder dark. A short bevel catches the long ceiling strips
        // without narrowing the distance between the two gauge faces.
        s.run(Oxide, x, -0.026, HEAD, 0.036);
        let gauge_face = x - sign * HEAD * 0.5;
        s.rect(
            Rail,
            Vec3::new(x - sign * 0.004, 0., 0.),
            Vec3::Z * LENGTH,
            Vec3::X * (HEAD - 0.008),
        );
        s.rect(
            Rail,
            Vec3::new(gauge_face, -0.004, 0.),
            Vec3::Y * 0.008,
            Vec3::NEG_Z * sign * LENGTH,
        );
        let a = Vec3::new(x + sign * (HEAD * 0.5 - 0.008), 0., 0.);
        let b = Vec3::new(x + sign * HEAD * 0.5, -0.008, 0.);
        s.rect(Rail, (a + b) * 0.5, Vec3::Z * sign * LENGTH, b - a);
        for i in 0..12 {
            let z = LENGTH * ((i as f32 + 0.5) / 12. - 0.5);
            // Rubber seat over a cast plinth. Omit the buried underside
            // where each of the 24 seats meets the concrete bed.
            let pad = Vec3::new(x, BED + 0.015, z);
            let rise = Vec3::Y * 0.03;
            s.rect(Dark, pad + rise * 0.5, Vec3::Z * 0.22, Vec3::X * 0.30);
            for side in [-1., 1.] {
                s.rect(
                    Concrete,
                    pad + Vec3::X * (side * 0.15),
                    Vec3::NEG_Z * (side * 0.22),
                    rise,
                );
                s.rect(
                    Concrete,
                    pad + Vec3::Z * (side * 0.11),
                    Vec3::X * (side * 0.30),
                    rise,
                );
            }
            // Two cast shoulders pin the base of the rail to the pad.
            // Only the sloping face and top are visible from above rail.
            for side in [-1., 1.] {
                let a = Vec3::new(x + side * 0.045, -0.144, z);
                let b = Vec3::new(x + side * 0.10, -0.119, z);
                let c = Vec3::new(x + side * 0.13, -0.17, z);
                let arm = Vec3::Z * side * 0.085;
                s.rect(Conduit, (a + b) * 0.5, arm, b - a);
                s.rect(Oxide, (b + c) * 0.5, arm, c - b);
                let d = Vec3::new(x + side * 0.066, -0.17, z);
                for offset in [-0.5, 0.5] {
                    let mut cap = [a, b, c, d].map(|p| p + arm * offset);
                    if offset > 0. {
                        cap.reverse();
                    }
                    s.face(Oxide, cap);
                }
            }
        }
    }
    if enclosed {
        let invert = BED - trench;
        s.rect(
            Dark,
            Vec3::new(0., invert + 0.003, 0.),
            Vec3::Z * 0.48,
            Vec3::X * 0.65,
        );
        for side in [-1., 1.] {
            s.block(
                Conduit,
                [side * 0.33, invert + 0.017, 0.],
                [0.036, 0.034, 0.52],
            );
        }
        for i in 0..10 {
            s.block(
                Conduit,
                [0., invert + 0.019, (i as f32 - 4.5) * 0.05],
                [0.624, 0.022, 0.022],
            );
        }
    }
}

// EN 14811 59R2 (Ri59N) and the existing Ferry Building corridor profile,
// eo_landmarks::tram. No second pavement or direct-fixation slab. The host
// places Y=0 at the same paint lift as the corridor and the same 4 mm step
// gives the dark flangeway depth without cutting into the street surface.
// The field and gauge widths and bitumen seal follow its inferred finish.
const MUNI_EMBEDDED: u32 = 1 << 20;
const MUNI_HEAD: f32 = 0.056;
const MUNI_GROOVE: f32 = 0.042;
const MUNI_LIP: f32 = 0.012;
const MUNI_JOINT: f32 = 0.006;
const MUNI_FIELD: f32 = 0.014;
const MUNI_CORNER: f32 = 0.012;

fn embedded_track(s: &mut Section) {
    let gauge_face = 1.435 * 0.5;
    let guard = gauge_face - MUNI_GROOVE;
    let edge = gauge_face + MUNI_HEAD;
    let recess = 0.004;
    for side in [-1., 1.] {
        let mut top = |f, inner, outer, y| {
            let c = Vec3::new(side * (inner + outer) * 0.5, y, 0.);
            s.rect(f, c, Vec3::Z * LENGTH, Vec3::X * (outer - inner));
        };
        top(Dark, guard - MUNI_LIP - MUNI_JOINT, guard - MUNI_LIP, 0.);
        top(Oxide, guard - MUNI_LIP, guard, 0.);
        top(Dark, guard, gauge_face, -recess);
        top(Oxide, gauge_face, gauge_face + MUNI_CORNER, 0.);
        top(Rail, gauge_face + MUNI_CORNER, edge - MUNI_FIELD, 0.);
        top(Oxide, edge - MUNI_FIELD, edge, 0.);
        top(Dark, edge, edge + MUNI_JOINT, 0.);
        // Both walls of the flangeway point into the recess. Its outer
        // wall is the gauge face, polished by wheel flange contact.
        for (finish, x, normal) in [(Rail, gauge_face, -side), (Oxide, guard, side)] {
            s.rect(
                finish,
                Vec3::new(x * side, -0.5 * recess, 0.),
                Vec3::Y * recess,
                Vec3::Z * (normal * LENGTH),
            );
        }
    }
}

fn track(bart: bool, caltrain: bool, enclosed: bool) -> Section {
    let mut s = Section::default();
    if caltrain && !enclosed {
        ballasted_track(&mut s);
    } else if !bart && !enclosed {
        embedded_track(&mut s);
        // Only the running profile belongs to the tram corridor overlap
        // mask in agents_common.wgsl. The OCS and platform come later.
        for vertex in &mut s.0.vertices {
            vertex.tag |= MUNI_EMBEDDED;
        }
    } else {
        direct_track(&mut s, bart, enclosed);
    }
    if bart {
        // Covered contact rail, carried on the non-boarding side.
        s.run(Dark, -1.31, 0.05, 0.11, 0.13);
        s.run(Tile, -1.31, 0.13, 0.24, 0.03);
        for z in [-2., 2.] {
            s.block(Concrete, [-1.31, -0.1075, z], [0.18, 0.185, 0.19]);
            // The metal retaining band wraps both edges of the guard.
            let band = Vec3::Z * 0.035;
            let center = Vec3::new(-1.31, 0.148, z);
            s.rect(Conduit, center, band, Vec3::X * 0.246);
            for side in [-1., 1.] {
                s.rect(
                    Conduit,
                    center + Vec3::new(side * 0.123, -0.018, 0.),
                    band * -side,
                    Vec3::Y * 0.036,
                );
            }
        }
    } else {
        // Contact plane at the collector of the matching electric car.
        let wire = if caltrain { 5.59 } else { 4.29 };
        s.run(Oxide, 0., wire + 0.009, 0.018, 0.018);
        s.run(Dark, 0., wire + 0.31, 0.019, 0.019);
        s.block(Steel, [0., wire + 0.16, 0.], [0.012, 0.286, 0.012]);
    }
    s
}

pub fn open_track(bart: bool, caltrain: bool) -> CookedBody {
    track(bart, caltrain, false).finish(bart, true)
}

const FACETS: usize = 18;
fn crown(i: usize, caltrain: bool) -> Vec3 {
    let theta = PI * i as f32 / FACETS as f32;
    let spring = if caltrain { 4.18 } else { 2.63 };
    Vec3::new(WALL * theta.cos(), spring + WALL * theta.sin(), 0.)
}

/// Ring seams, service runs and wall brackets follow the visible details in
/// https://commons.wikimedia.org/wiki/File:Toward_the_Transbay_Tube.jpg
/// https://commons.wikimedia.org/wiki/File:Muni_Castro_Tunnel.jpg
/// https://commons.wikimedia.org/wiki/File:Twin_Peaks_Tunnel.jpg
pub fn tunnel(bart: bool, caltrain: bool) -> CookedBody {
    let mut s = track(bart, caltrain, true);
    let spring = crown(0, caltrain).y;
    for sign in [-1., 1.] {
        s.rect(
            Concrete,
            Vec3::new(sign * WALL, (spring + BED) * 0.5, 0.),
            Vec3::Z * LENGTH * sign,
            Vec3::Y * (spring - BED),
        );
        for z in [-3., -1., 1., 3.] {
            s.rect(
                Invert,
                Vec3::new(sign * (WALL - 0.008), (spring + BED) * 0.5, z),
                Vec3::Z * 0.034 * sign,
                Vec3::Y * (spring - BED),
            );
        }
        s.run(Conduit, sign * (WALL - 0.1), 0.78, 0.2, 0.07);
        for y in [0.85, 0.94, 1.04] {
            s.run(Dark, sign * (WALL - 0.08), y, 0.08, 0.064);
        }
        s.run(Conduit, sign * (WALL - 0.075), 2.006, 0.078, 0.055);
        for z in [-2., 2.] {
            // Cleats tie the feed and the two lower cable runs into
            // the concrete. The upper pipe once hung off the liner.
            s.block(
                Conduit,
                [sign * (WALL - 0.018), 2.006, z],
                [0.036, 0.19, 0.10],
            );
            s.block(
                Steel,
                [sign * (WALL - 0.08), 2.006, z],
                [0.106, 0.078, 0.032],
            );
            s.block(
                Conduit,
                [sign * (WALL - 0.028), 0.89, z],
                [0.056, 0.76, 0.064],
            );
            s.block(
                Steel,
                [sign * (WALL - 0.132), 0.943, z],
                [0.024, 0.256, 0.035],
            );
            s.brace(
                Conduit,
                Vec3::new(sign * (WALL - 0.045), 0.56, z),
                Vec3::new(sign * (WALL - 0.17), 0.75, z),
                0.039,
                0.052,
            );
        }
    }
    for i in 0..FACETS {
        let (a, b) = (crown(i, caltrain), crown(i + 1, caltrain));
        s.rect(Concrete, (a + b) * 0.5, Vec3::Z * LENGTH, b - a);
        let inset = ((a + b) * 0.5 - Vec3::Y * spring).normalize() * 0.008;
        for z in [-3., -1., 1., 3.] {
            s.rect(
                Invert,
                (a + b) * 0.5 - inset + Vec3::Z * z,
                Vec3::Z * 0.034,
                b - a,
            );
        }
    }
    // Offset from the head of the car. The brackets stand out against
    // the liner at grazing incidence from the forward ride camera.
    for x in [-0.95, 0.95] {
        let y = spring + 1.996;
        s.run(Conduit, x, y, 0.118, 0.123);
        s.run(Dark, x, y - 0.085, 0.065, 0.047);
        s.block(Steel, [x, y - 0.116, 0.], [0.19, 0.027, 0.07]);
        s.block(Conduit, [x, y + 0.059, 0.], [0.034, 0.3, 0.064]);
    }
    s.block(Conduit, [-WALL + 0.058, 2.078, 0.1], [0.071, 0.15, 0.082]);
    s.block(Dark, [-WALL + 0.06, 2.24, 0.], [0.12, 0.19, 1.35]);
    s.block(Light, [-WALL + 0.137, 2.24, 0.], [0.034, 0.087, 1.19]);
    for z in [-0.615, 0.615] {
        s.block(Conduit, [-WALL + 0.137, 2.24, z], [0.052, 0.111, 0.04]);
    }
    // Cage around the exposed diffuser. Carry each rib underneath the
    // lamp where it is visible from the track and through a side window.
    for y in [2.211, 2.269] {
        s.block(Conduit, [-WALL + 0.164, y, 0.], [0.012, 0.008, 1.23]);
    }
    for i in -3..=3 {
        let p = Vec3::new(-WALL + 0.171, 2.24, i as f32 * 0.15);
        let width = Vec3::NEG_Z * 0.009;
        s.rect(Steel, p, width, Vec3::Y * 0.114);
        for side in [-1., 1.] {
            s.rect(
                Steel,
                p + Vec3::new(-0.026, 0.057 * side, 0.),
                width * -side,
                Vec3::X * 0.052,
            );
        }
    }
    // A weatherproof junction box between the conduit and cable tray.
    // Raised lip and captive lugs read from a passing train even when
    // the face is nearly parallel to the viewing ray.
    s.block(Conduit, [WALL - 0.078, 1.52, 0.63], [0.156, 0.482, 0.368]);
    s.block(Dark, [WALL - 0.162, 1.52, 0.63], [0.012, 0.452, 0.338]);
    s.block(Steel, [WALL - 0.178, 1.52, 0.63], [0.02, 0.436, 0.324]);
    for z in [0.52, 0.74] {
        s.block(Conduit, [WALL - 0.081, 1.87, z], [0.046, 0.219, 0.046]);
        s.block(Conduit, [WALL - 0.081, 1.175, z], [0.036, 0.209, 0.036]);
        s.block(Oxide, [WALL - 0.081, 1.256, z], [0.059, 0.046, 0.059]);
        for y in [1.346, 1.694] {
            s.block(Conduit, [WALL - 0.194, y, z], [0.012, 0.022, 0.022]);
        }
    }
    s.finish(bart, true)
}

/// A distant shadow across a streamed cut in the lining. Keep the face on
/// the positive end so the regular module pose applies the same bend miter.
/// One pair of arch edges per quad, fanning out from the bed centre.
pub fn tunnel_horizon(caltrain: bool) -> CookedBody {
    let mut s = Section::default();
    let end = Vec3::Z * (LENGTH * 0.5);
    let bed = end + Vec3::Y * BED;
    let mut rim = vec![bed + Vec3::X * WALL];
    rim.extend((0..=FACETS).map(|i| end + crown(i, caltrain)));
    rim.push(bed - Vec3::X * WALL);
    for p in rim.windows(3).step_by(2) {
        s.face(Dark, [bed, p[2], p[1], p[0]]);
    }
    s.finish(false, true)
}

/// Only the enclosed legacy halls have a back wall across the entire
/// module. Keep the platform on +X at either end so its surveyed fit
/// terminates at that wall without spilling into the adjacent island.
pub fn hall_horizon(bart: bool, positive_end: bool) -> CookedBody {
    let mut s = Section::default();
    let [edge, _, width] = platform(bart, false);
    let back = edge + width;
    let end = if positive_end { 1. } else { -1. };
    s.rect(
        Dark,
        Vec3::new(
            (back - WALL) * 0.5,
            (HEIGHT + BED) * 0.5,
            end * LENGTH * 0.5,
        ),
        Vec3::NEG_X * end * (back + WALL),
        Vec3::Y * (HEIGHT - BED),
    );
    s.finish(bart, true)
}

/// Place at both ends of a hall, centred on the transition to the tunnel.
/// Leave the running track and overhead contact wire clear of the arch.
pub fn headwall(bart: bool, positive_x: bool) -> CookedBody {
    let [edge, _, width] = platform(bart, false);
    portal(edge + width, HEIGHT).finish(bart, positive_x)
}

fn portal(back: f32, height: f32) -> Section {
    let mut s = Section::default();
    // A small reveal inside the barrel keeps the arch soffit distinct
    // from the liner. The two end faces have the same depth as the cheek.
    let end = Vec3::Z * 0.06;
    let spring = Vec3::Y * crown(0, false).y;
    let radius = WALL - 0.07;
    let rim = |i| spring + (crown(i, false) - spring) * (radius / WALL);
    let w = back - radius;
    s.block(
        Concrete,
        [radius + w * 0.5, (height + BED) * 0.5, 0.],
        [w, height - BED, 2. * end.z],
    );
    s.block(
        Concrete,
        [-(WALL + radius) * 0.5, (height + BED) * 0.5, 0.],
        [WALL - radius, height - BED, 2. * end.z],
    );
    for i in 0..FACETS {
        let (a, b) = (rim(i), rim(i + 1));
        let c = Vec3::new(a.x, height, 0.);
        let d = Vec3::new(b.x, height, 0.);
        s.face(Concrete, [a + end, c + end, d + end, b + end]);
        s.face(Concrete, [a - end, b - end, d - end, c - end]);
        s.face(Concrete, [a - end, a + end, b + end, b - end]);
    }
    s
}

// A flush joint is part of the surface. Leave the top of the substrate
// hidden, avoiding coplanar decals and cracks at oblique camera angles.
fn panels(
    s: &mut Section,
    finish: Finish,
    left: f32,
    right: f32,
    h: f32,
    count: usize,
    joint: f32,
) {
    let width = right - left;
    let center = (right + left) * 0.5;
    for (x, normal) in [(left, -1.), (right, 1.)] {
        s.rect(
            finish,
            Vec3::new(x, h - 0.02, 0.),
            Vec3::Y * 0.04,
            Vec3::Z * normal * LENGTH,
        );
    }
    let pitch = LENGTH / count as f32;
    // Only the outer vertices follow the miter at each end of a bend.
    // Keep all joints away from those vertices.
    let mut start = -LENGTH * 0.5;
    for i in 0..count {
        let z = -LENGTH * 0.5 + pitch * (i as f32 + 0.5);
        let end = z - joint * 0.5;
        s.rect(
            finish,
            Vec3::new(center, h, (start + end) * 0.5),
            Vec3::Z * (end - start),
            Vec3::X * width,
        );
        s.rect(
            Conduit,
            Vec3::new(center, h, z),
            Vec3::Z * joint,
            Vec3::X * width,
        );
        start = z + joint * 0.5;
    }
    let end = LENGTH * 0.5;
    s.rect(
        finish,
        Vec3::new(center, h, (start + end) * 0.5),
        Vec3::Z * (end - start),
        Vec3::X * width,
    );
}

fn deck(s: &mut Section, edge: f32, height: f32, width: f32, outside: bool, floor: Finish) {
    platform_deck(s, edge, height, width, outside, floor);
    bench(s, edge + width - 1., height);
}

fn platform_support(s: &mut Section, edge: f32, height: f32, width: f32, outside: bool) {
    let back = edge + width;
    // Leave the strip below the cantilever free. The yellow warning ends
    // flush against the walking surface. No coplanar overlay on the floor.
    let base = if outside { -0.40 } else { BED };
    let depth = height - base - 0.22;
    s.run(
        Invert,
        (edge + back + 0.52) * 0.5,
        base + depth * 0.5,
        width - 0.52,
        depth,
    );
    s.run(Concrete, (edge + back) * 0.5, height - 0.13, width, 0.18);
}

fn platform_deck(
    s: &mut Section,
    edge: f32,
    height: f32,
    width: f32,
    outside: bool,
    floor: Finish,
) {
    let back = edge + width;
    platform_support(s, edge, height, width, outside);
    let seam = edge + WARNING;
    panels(s, Warning, edge, seam, height, 8, 0.007);
    // Separate metal nosing and joint at the inner edge of the tactile panels.
    s.run(Steel, edge - 0.003, height - 0.056, 0.006, 0.032);
    s.run(Conduit, seam + 0.018, height - 0.02, 0.036, 0.04);
    match floor {
        Terrazzo => {
            let start = seam + 0.036;
            let pitch = (back - start) / 4.;
            for i in 0..4 {
                let left = start + pitch * i as f32;
                s.run(Conduit, left + 0.003, height - 0.02, 0.006, 0.04);
                panels(s, floor, left + 0.006, left + pitch, height, 8, 0.006);
            }
        }
        Concrete => panels(s, floor, seam + 0.036, back, height, 4, 0.008),
        _ => s.run(
            floor,
            (seam + 0.036 + back) * 0.5,
            height - 0.02,
            width - WARNING - 0.036,
            0.04,
        ),
    }
}

fn bench(s: &mut Section, x: f32, height: f32) {
    // Stainless seat pan, slats, backrest and three pairs of armrests.
    for z in [-0.92, 0.92] {
        s.block(Steel, [x, height + 0.2115, z], [0.32, 0.327, 0.105]);
        s.block(Dark, [x, height + 0.024, z], [0.46, 0.048, 0.20]);
    }
    s.block(Dark, [x, height + 0.4, 0.], [0.47, 0.05, 2.24]);
    for dx in [-0.2, -0.1, 0., 0.1, 0.2] {
        s.block(Steel, [x + dx, height + 0.44, 0.], [0.09, 0.03, 2.24]);
    }
    for z in [-1.1, -0.37, 0.37, 1.1] {
        s.block(Steel, [x + 0.225, height + 0.656, z], [0.047, 0.404, 0.042]);
        s.block(Steel, [x + 0.024, height + 0.654, z], [0.38, 0.035, 0.034]);
    }
    s.block(Steel, [x + 0.18, height + 0.77, 0.], [0.04, 0.18, 2.24]);
}

// Visual references for the station families. These inform the forms and
// surface palette only. No photographic pixels are baked into the models.
// https://commons.wikimedia.org/wiki/File:BART_train_at_Montgomery_station,_October_2017.jpg
// https://commons.wikimedia.org/wiki/File:BART_trains_at_Powell_Street_station,_December_2023.jpg
// https://commons.wikimedia.org/wiki/File:New_trains_at_24th_Street_Mission_station,_February_2019.jpg
// https://commons.wikimedia.org/wiki/File:Glen_Park_station_platform,_March_2018.JPG
// https://commons.wikimedia.org/wiki/File:Shuttle_train_at_Chinatown_station_(1),_November_2022.jpg
// https://commons.wikimedia.org/wiki/File:Northbound_test_train_at_Union_Square_Market_Street_station,_November_2022.jpg
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Style {
    Market,
    Civic,
    Mission,
    GlenPark,
    Metro,
    Central,
    Chinatown,
}

impl Style {
    fn bart(self) -> bool {
        matches!(
            self,
            Self::Market | Self::Civic | Self::Mission | Self::GlenPark
        )
    }
    fn floor(self) -> Finish {
        match self {
            Self::Market | Self::Metro | Self::Mission => Paver,
            Self::GlenPark => Concrete,
            Self::Civic | Self::Central | Self::Chinatown => Terrazzo,
        }
    }
}

// Return panels spring from the wall above the sign and meet the
// suspended ceiling. Split the lining with transverse ribs and reveals.
fn haunch(s: &mut Section, x: f32, inward: f32, start: f32) {
    let point = |i: usize| {
        let t = i as f32 * PI / 16.;
        Vec3::new(
            x + inward * 1.38 * (1. - t.cos()),
            start + (HEIGHT - start) * t.sin(),
            0.,
        )
    };
    for i in 0..8 {
        let (a, b) = (point(i), point(i + 1));
        let span = b - a;
        let n = Vec3::new(inward * span.y, -inward * span.x, 0.).normalize();
        let center = (a + b) * 0.5;
        s.rect(Soffit, center, -Vec3::Z * inward * LENGTH, span);
        s.rect(
            Dark,
            a + n * 0.004,
            -Vec3::Z * inward * LENGTH,
            span.normalize() * 0.027,
        );
        for z in [-3., -1., 1., 3.] {
            s.rect(
                Conduit,
                center + Vec3::Z * z + n * 0.009,
                -Vec3::Z * inward * 0.024,
                span,
            );
        }
    }
}

fn wall(s: &mut Section, style: Style, x: f32, h: f32, inward: f32) {
    let trackside = inward > 0.;
    let bottom = if trackside { BED } else { h };
    let top = if style == Style::Chinatown {
        h + 2.13
    } else {
        HEIGHT
    };
    let outer = x - inward * 0.08;
    let finish = match style {
        Style::Metro => Brick,
        Style::GlenPark => Invert,
        Style::Central | Style::Mission => Concrete,
        _ => Tile,
    };
    s.run(finish, outer, (top + bottom) * 0.5, 0.16, top - bottom);
    let skin = |s: &mut Section, material, depth, lo, hi| {
        s.run(
            material,
            x + inward * depth * 0.5,
            (lo + hi) * 0.5,
            depth,
            hi - lo,
        );
    };
    // The fixed name board occupies h+1.36 to h+1.94. Everything in
    // that band must fit under its 23 mm mounting clearance.
    skin(s, Conduit, 0.038, h, h + 0.17);
    skin(s, Steel, 0.044, h + 0.17, h + 0.195);
    for z in [-3., -1., 1., 3.] {
        s.rect(
            Conduit,
            Vec3::new(x + inward * 0.003, (top + h + 0.195) * 0.5, z),
            Vec3::Y * (top - h - 0.195),
            Vec3::Z * inward * 0.015,
        );
    }
    match style {
        Style::Market | Style::Civic => {
            // Continuous horizontal courses under the dark crown fascia.
            for i in 1..=5 {
                let y = h + 0.2 + i as f32 * 0.569;
                skin(s, Concrete, 0.006, y, y + 0.012);
            }
            skin(s, Dark, 0.046, HEIGHT - 0.83, HEIGHT - 0.24);
            skin(s, Steel, 0.057, HEIGHT - 0.87, HEIGHT - 0.83);
            skin(
                s,
                if style == Style::Market { Oxide } else { Band },
                0.062,
                HEIGHT - 0.48,
                HEIGHT - 0.28,
            );
        }
        Style::GlenPark => {
            // Vertical board-formed concrete fins, interrupted at the
            // sign band so the lettering stays visible along the track.
            for i in 0..16 {
                let z = (i as f32 - 7.5) * 0.5;
                for (lo, hi) in [(h + 0.20, h + 1.29), (h + 2., HEIGHT)] {
                    s.block(
                        Concrete,
                        [x + inward * 0.07, (lo + hi) * 0.5, z],
                        [0.14, hi - lo, 0.12],
                    );
                }
            }
        }
        Style::Mission | Style::Metro => {
            skin(
                s,
                if style == Style::Mission { Oxide } else { Band },
                0.016,
                h + 1.18,
                h + 2.24,
            );
            for y in [h + 1.15, h + 2.24] {
                skin(s, Steel, 0.022, y, y + 0.03);
            }
            for i in 0..5 {
                let y = h + 0.33 + i as f32 * 0.166;
                skin(s, Invert, 0.004, y, y + 0.012);
            }
        }
        Style::Central => {
            for y in [h + 0.53, h + 0.82, HEIGHT - 0.92] {
                skin(s, Steel, 0.105, y, y + 0.09);
            }
            for z in [-2., 2.] {
                s.block(
                    Conduit,
                    [x + inward * 0.07, h + 0.72, z],
                    [0.07, 0.63, 0.051],
                );
            }
        }
        Style::Chinatown => {
            skin(s, Dark, 0.017, h + 1.26, h + 2.04);
            haunch(s, x, inward, top);
        }
    }
    if trackside {
        skin(s, Dark, 0.12, 0.01, 0.24);
        for y in [0.315, 0.435, 0.56] {
            skin(s, Conduit, 0.134, y, y + 0.084);
        }
        for z in [-2.5, 0., 2.5] {
            s.block(Steel, [x + 0.152, 0.429, z], [0.036, 0.52, 0.058]);
        }
    }
}

// Opal bell diffusers have a cylindrical skirt and a tapered crown.
fn pendant(s: &mut Section, x: f32, z: f32) {
    s.block(Conduit, [x, HEIGHT - 0.32, z], [0.026, 0.64, 0.026]);
    s.block(Steel, [x, HEIGHT - 0.635, z], [0.153, 0.055, 0.153]);
    for i in 0..12 {
        let at = |k: usize, r: f32, drop: f32| {
            let a = k as f32 * PI / 6.;
            Vec3::new(x + r * a.cos(), HEIGHT - drop, z + r * a.sin())
        };
        for (finish, r0, y0, r1, y1) in [
            (Light, 0.062, 0.661, 0.186, 0.805),
            (Light, 0.186, 0.805, 0.195, 0.91),
            (Steel, 0.195, 0.91, 0.19, 0.927),
            (Light, 0.19, 0.927, 0.008, 0.929),
        ] {
            s.face(
                finish,
                [
                    at(i, r0, y0),
                    at(i + 1, r0, y0),
                    at(i + 1, r1, y1),
                    at(i, r1, y1),
                ],
            );
        }
    }
}

pub fn station(bart: bool, positive_x: bool) -> CookedBody {
    station_style(if bart { Style::Market } else { Style::Metro }, positive_x)
}

// Clad columns and the returned collars at the footing and capital.
// https://commons.wikimedia.org/wiki/File:Outbound_S_Shuttle_train_at_Powell_station,_December_2017.jpg
// https://commons.wikimedia.org/wiki/File:BART_train_at_Montgomery_station,_October_2017.jpg
fn round_pier(s: &mut Section, x: f32, z: f32, h: f32, soffit: f32) {
    let profile = [
        (h, 0.299),
        (h + 0.10, 0.299),
        (h + 0.12, 0.268),
        (h + 0.15, 0.266),
        (soffit - 0.104, 0.266),
        (soffit - 0.08, 0.259),
        (soffit, 0.269),
    ];
    const COUNT: usize = 16;
    for i in 0..COUNT {
        let at = |j: usize, (y, r): (f32, f32)| {
            let angle = (j % COUNT) as f32 * (2. * PI / COUNT as f32);
            Vec3::new(x + r * angle.cos(), y, z + r * angle.sin())
        };
        let finishes = [Conduit, Rail, Dark, Steel, Conduit, Steel];
        for (finish, pair) in finishes.into_iter().zip(profile.windows(2)) {
            s.face(
                finish,
                [
                    at(i, pair[0]),
                    at(i, pair[1]),
                    at(i + 1, pair[1]),
                    at(i + 1, pair[0]),
                ],
            );
        }
    }
}

// Utility panels in the central subway sit on the column, facing along
// the platform. The recessed grille, button and indicator retain their
// own materials under the strip lights. All detail stays behind the aisle.
// https://commons.wikimedia.org/wiki/File:Northbound_test_train_at_Union_Square_Market_Street_station,_November_2022.jpg
fn station_panel(s: &mut Section, post: f32, z: f32, h: f32) {
    let y = h + 1.275;
    s.block(Conduit, [post, y, z - 0.027], [0.303, 0.57, 0.054]);
    s.block(Steel, [post, y, z - 0.061], [0.28, 0.551, 0.014]);
    let mut inset = |finish, x, dy, w, height| {
        s.rect(
            finish,
            Vec3::new(post + x, y + dy, z - 0.07),
            Vec3::NEG_X * w,
            Vec3::Y * height,
        );
    };
    for i in 0..7 {
        inset(Dark, 0., 0.058 + i as f32 * 0.019, 0.138, 0.009);
    }
    for x in [-0.116, 0.116] {
        for dy in [-0.253, 0.253] {
            inset(Conduit, x, dy, 0.012, 0.012);
        }
    }
    inset(Call, 0., 0.222, 0.18, 0.028);
    inset(Amber, 0., -0.045, 0.044, 0.013);
    s.block(Dark, [post, y - 0.16, z - 0.076], [0.108, 0.108, 0.016]);
    s.block(Call, [post, y - 0.16, z - 0.097], [0.077, 0.077, 0.026]);
}

pub(crate) fn station_style(style: Style, positive_x: bool) -> CookedBody {
    let bart = style.bart();
    let mut s = track(bart, false, true);
    let [edge, h, width] = platform(bart, false);
    deck(&mut s, edge, h, width, false, style.floor());
    let back = edge + width;
    wall(&mut s, style, -WALL, h, 1.);
    wall(&mut s, style, back, h, -1.);
    let vault = style == Style::Chinatown;
    let ceiling = if matches!(style, Style::Market | Style::Mission | Style::Central) {
        Soffit
    } else {
        Concrete
    };
    s.run(
        ceiling,
        (back - WALL) * 0.5,
        HEIGHT + 0.11,
        back + WALL,
        0.22,
    );
    let inset = if vault { 1.52 } else { 0. };
    let gauge = back + WALL - 2. * inset;
    let divisions = if style == Style::Civic { 30 } else { 12 };
    for i in 0..divisions {
        let x = -WALL + inset + gauge * (i as f32 + 0.5) / divisions as f32;
        s.run(
            if style == Style::Market {
                Concrete
            } else {
                Conduit
            },
            x,
            HEIGHT - 0.055,
            0.038,
            0.11,
        );
    }
    for x in [
        (-1.78_f32).max(-WALL + inset),
        edge + 0.52,
        back - 1.04_f32.max(inset),
    ] {
        s.run(Steel, x, HEIGHT - 0.205, 0.29, 0.19);
        for z in [-2., 2.] {
            s.block(Light, [x, HEIGHT - 0.32, z], [0.194, 0.04, 3.81]);
        }
    }
    if style == Style::Market {
        for z in [-2., 2.] {
            pendant(&mut s, edge + 1.8, z);
        }
    }
    let post = back - 1.;
    let z = 2.88;
    let foot = h + 0.35;
    let soffit = HEIGHT - 0.68;
    let cladding = match style {
        Style::Central | Style::Market | Style::Civic => Steel,
        Style::Chinatown => Soffit,
        Style::Metro => Brick,
        Style::Mission | Style::GlenPark => Concrete,
    };
    if matches!(style, Style::Market | Style::Civic) {
        round_pier(&mut s, post, z, h, soffit);
    } else {
        s.block(
            cladding,
            [post, (soffit + foot) * 0.5, z],
            [0.54, soffit - foot, 0.54],
        );
        s.block(Conduit, [post, h + 0.175, z], [0.575, 0.35, 0.575]);
        s.block(Steel, [post, foot + 0.027, z], [0.56, 0.054, 0.56]);
        if matches!(style, Style::Central | Style::Chinatown) {
            station_panel(&mut s, post, z - 0.27, h);
            // Folded returns, split panels and shadow lines on the exposed shaft.
            for side in [-1., 1.] {
                s.block(
                    Steel,
                    [post - 0.27, (soffit + foot) * 0.5, z + side * 0.261],
                    [0.019, soffit - foot, 0.023],
                );
                for y in [h + 0.62, h + 2.01, soffit - 0.2] {
                    s.rect(
                        Conduit,
                        Vec3::new(post, y, z + side * 0.272),
                        Vec3::X * side * 0.518,
                        Vec3::Y * 0.009,
                    );
                    s.rect(
                        Conduit,
                        Vec3::new(post + side * 0.272, y, z),
                        Vec3::NEG_Z * side * 0.518,
                        Vec3::Y * 0.009,
                    );
                }
            }
        }
    }
    if style == Style::Mission {
        for row in 0..4 {
            for col in 0..3 {
                let f = [Brick, Tile, Ceramic, Oxide][(row * 3 + col * 5 + row / 2) % 4];
                let center = Vec3::new(
                    post - 0.275,
                    h + 0.95 + row as f32 * 0.182,
                    z + (col as f32 - 1.) * 0.18,
                );
                s.rect(f, center, Vec3::Z * 0.17, Vec3::Y * 0.172);
            }
        }
    }
    let span = width - if vault { 0.72 } else { 0.05 };
    s.block(
        ceiling,
        [edge + span * 0.5, HEIGHT - 0.52, z],
        [span, 0.32, 0.54],
    );
    s.finish(bart, positive_x)
}

// The blue-green wind screens and glazed roof follow the T and N shelters.
// Leave open gaps between bays. The solid upright framing carries the canopy
// on the side away from the boarding edge and clear of the overhead wire.
// https://commons.wikimedia.org/wiki/File:Northbound_train_at_UCSF_Chase_Center_station,_August_2019.JPG
// https://commons.wikimedia.org/wiki/File:Embarcadero_and_Folsom_station_with_train,_July_2017.JPG
fn shelter(s: &mut Section, back: f32, h: f32) {
    let post = back - 0.52;
    let roof = h + 3.09;
    let front = back - 3.79;
    let rear = back - 0.21;
    let mid = (front + rear) * 0.5;
    for z in [-2.28, 2.28] {
        s.block(Conduit, [post, h + 0.047, z], [0.233, 0.094, 0.248]);
        s.block(Patina, [post, h + 1.534, z], [0.106, 2.88, 0.117]);
        s.block(Steel, [post, h + 0.17, z], [0.139, 0.152, 0.145]);
        for side in [-1., 1.] {
            for dx in [-0.092, 0.092] {
                s.block(
                    Oxide,
                    [post + dx, h + 0.104, z + side * 0.092],
                    [0.025, 0.02, 0.025],
                );
            }
            s.block(
                Conduit,
                [post, roof - 0.704, z + side * 0.064],
                [0.117, 0.148, 0.013],
            );
        }
        s.block(Patina, [mid, roof - 0.068, z], [rear - front, 0.112, 0.092]);
        s.brace(
            Patina,
            Vec3::new(post, roof - 0.735, z),
            Vec3::new(post - 1.28, roof - 0.119, z),
            0.078,
            0.075,
        );
    }
    for x in [front, mid, rear] {
        s.block(Patina, [x, roof, 0.], [0.078, 0.133, 5.42]);
        s.block(Steel, [x, roof + 0.076, 0.], [0.081, 0.019, 5.42]);
    }
    for z in [-2.67, -1.335, 0., 1.335, 2.67] {
        s.block(Patina, [mid, roof + 0.014, z], [rear - front, 0.064, 0.058]);
    }
    s.rect(
        Bottle,
        Vec3::new(mid, roof + 0.052, 0.),
        Vec3::Z * 5.34,
        Vec3::X * (rear - front),
    );
    // The edge of the laminated glass is denser than the sheet. Fit the
    // two panes behind the seat backs in the steel channels.
    for y in [h + 0.184, h + 2.31] {
        s.block(Patina, [post, y, 0.], [0.064, 0.052, 4.5]);
    }
    s.block(Patina, [post, h + 1.245, 0.], [0.052, 2.1, 0.048]);
    for z in [-1.125, 1.125] {
        s.rect(
            Bottle,
            Vec3::new(post, h + 1.247, z),
            Vec3::Z * 2.21,
            Vec3::Y * 2.08,
        );
        // The dark gasket turns up the mullions. Two subdued etched
        // bands remain visible when the sky reflects in the glass.
        for side in [-1., 1.] {
            s.block(
                Conduit,
                [post, h + 1.247, z + side * 1.088],
                [0.036, 2.074, 0.038],
            );
            for dy in [1.282, 1.314] {
                s.rect(
                    Soffit,
                    Vec3::new(post + side * 0.003, h + dy, z),
                    Vec3::NEG_Z * side * 2.13,
                    Vec3::Y * 0.012,
                );
            }
        }
    }
    s.block(Conduit, [mid, roof - 0.102, 0.], [0.143, 0.071, 2.48]);
    s.block(Light, [mid, roof - 0.159, 0.], [0.108, 0.043, 2.32]);
}

// Long island platforms under sheeted roofs at the Caltrain terminus.
// https://commons.wikimedia.org/wiki/File:4th_and_King_Station.jpg
fn shed(s: &mut Section, back: f32, h: f32, caltrain: bool) {
    let frame = if caltrain { Soffit } else { Concrete };
    let axis = back - 2.;
    for z in [-3., 3.] {
        let post = back - 1.;
        s.block(Conduit, [post, h + 0.054, z], [0.27, 0.108, 0.27]);
        s.block(frame, [post, h + 1.61, z], [0.154, 3.1, 0.16]);
        s.block(frame, [axis, h + 3.17, z], [3.9, 0.12, 0.128]);
        s.brace(
            frame,
            Vec3::new(post, h + 2.46, z),
            Vec3::new(post - 1.59, h + 3.12, z),
            0.094,
            0.118,
        );
        s.block(Steel, [post, h + 2.48, z], [0.204, 0.21, 0.17]);
        // Web plates and flanges break up the underside of the girders.
        // Fasteners sit proud of the flange rather than floating below.
        s.block(Conduit, [axis, h + 3.099, z], [3.9, 0.022, 0.191]);
        for x in [axis - 1.76, axis + 1.75] {
            for offset in [-0.061, 0.061] {
                s.block(Steel, [x, h + 3.079, z + offset], [0.036, 0.018, 0.036]);
            }
        }
        for side in [-1., 1.] {
            s.block(
                Conduit,
                [post, h + 2.48, z + side * 0.096],
                [0.062, 0.056, 0.022],
            );
            s.block(
                Oxide,
                [post - 0.107, h + 0.118, z + side * 0.107],
                [0.031, 0.02, 0.031],
            );
        }
    }
    s.run(frame, axis, h + 3.3, 4., 0.14);
    for i in 0..=8 {
        s.run(
            if caltrain { Conduit } else { Oxide },
            back - 4. + i as f32 * 0.496,
            h + 3.386,
            0.03,
            0.032,
        );
    }
    for x in [back - 4.02, back - 0.022] {
        s.run(Conduit, x, h + 3.23, 0.05, 0.236);
        s.run(Steel, x, h + 3.37, 0.085, 0.044);
    }
    s.block(Conduit, [axis, h + 3.186, 0.], [0.2, 0.088, 3.52]);
    s.block(Light, [axis, h + 3.114, 0.], [0.11, 0.056, 3.36]);
    // Surface-mount feed to the luminaire and a rainwater leader on
    // the back of one post. Keep both clear of the seats and name board.
    s.run(Conduit, axis - 0.218, h + 3.208, 0.038, 0.044);
    s.block(
        Steel,
        [axis - 0.159, h + 3.198, 1.573],
        [0.118, 0.049, 0.064],
    );
    let pipe = back - 0.807;
    s.block(Conduit, [pipe, h + 1.544, 3.], [0.088, 3.088, 0.088]);
    for y in [0.26, 1.52, 2.88] {
        s.block(Steel, [back - 0.838, h + y, 3.], [0.175, 0.047, 0.113]);
    }
}

/// A freestanding platform for dedicated rights of way, with a canopy and
/// guardrail at the rear. Street stops use the separate name board only.
pub fn surface(bart: bool, positive_x: bool, caltrain: bool) -> CookedBody {
    let mut s = track(bart, caltrain, false);
    let [edge, h, width] = platform(bart, caltrain);
    deck(
        &mut s,
        edge,
        h,
        width,
        true,
        if bart { Paver } else { Concrete },
    );
    let back = edge + width;
    if !bart && !caltrain {
        shelter(&mut s, back, h);
    } else {
        shed(&mut s, back, h, caltrain);
    }
    let railing = if !bart && !caltrain { Patina } else { Steel };
    for z in [-3., -1., 1., 3.] {
        s.block(Conduit, [back - 0.1, h + 0.029, z], [0.134, 0.058, 0.135]);
        s.block(railing, [back - 0.1, h + 0.55, z], [0.059, 1.06, 0.059]);
    }
    for y in [0.24, 0.49, 0.74, 1.10] {
        s.run(railing, back - 0.1, h + y, 0.052, 0.04);
    }
    s.finish(bart, positive_x)
}

// Face the print toward the observer on either side of the board. Viewed
// from +X, left to right runs down -Z. Its mirror reverses texture U too.
fn board(s: &mut Section, x: f32, y: f32, length: f32, faces: &[f32]) {
    let h = length * 0.117;
    s.block(Dark, [x, y, 0.], [0.11, h + 0.08, length + 0.12]);
    for &sign in faces {
        s.rect(
            Display,
            Vec3::new(x + sign * 0.058, y, 0.),
            Vec3::NEG_Z * sign * length,
            Vec3::Y * h,
        );
    }
    for sign in [-1., 1.] {
        s.block(
            Steel,
            [x, y + sign * (h * 0.5 + 0.035), 0.],
            [0.124, 0.016, length + 0.14],
        );
        let z = sign * (length * 0.5 + 0.043);
        s.block(Conduit, [x, y, z], [0.118, h + 0.052, 0.034]);
        // Captive fittings and the returns of the folded metal rail.
        for side in faces {
            for d in [-0.36, 0.36] {
                s.block(
                    Steel,
                    [x + side * 0.063, y + d * h, z],
                    [0.008, 0.022, 0.022],
                );
            }
        }
    }
}

// Transverse signs face down the platform on both sides. Keep these with
// the fixed-interval name plates, not the stretched track sections. That
// preserves letter proportions along the wall and the spacing of hangers.
// https://commons.wikimedia.org/wiki/File:BART_16th_Street_Mission_platform_January_2026_2.jpg
// https://commons.wikimedia.org/wiki/File:Van_Ness_station_with_new_escalator,_March_2019.JPG
fn suspended_board(s: &mut Section, edge: f32, h: f32) {
    let x = edge + 2.10;
    let y = h + 2.71;
    let w = 2.42;
    let top = y + 0.20;
    s.block(Dark, [x, y, 0.], [w + 0.18, 0.4, 0.123]);
    for side in [-1., 1.] {
        let rod = x + side * 0.91;
        s.block(
            Conduit,
            [rod, (top + HEIGHT) * 0.5, 0.],
            [0.026, HEIGHT - top, 0.026],
        );
        s.block(Steel, [rod, top + 0.033, 0.], [0.064, 0.066, 0.064]);
        s.block(Conduit, [rod, HEIGHT - 0.014, 0.], [0.14, 0.028, 0.11]);
        s.block(Conduit, [x + 1.292 * side, y, 0.], [0.034, 0.409, 0.135]);
        s.rect(
            Wayfinding,
            Vec3::new(x, y, side * 0.064),
            Vec3::X * w * side,
            Vec3::Y * (w * 0.117),
        );
        s.rect(
            Band,
            Vec3::new(x, y - 0.167, side * 0.064),
            Vec3::X * w * side,
            Vec3::Y * 0.024,
        );
        s.rect(
            Amber,
            Vec3::new(x + side * 1.244, y + 0.121, side * 0.064),
            Vec3::X * side * 0.018,
            Vec3::Y * 0.018,
        );
    }
    s.block(Steel, [x, y - 0.206, 0.], [2.56, 0.012, 0.101]);
}

/// Place on the track axis, facing the platform from the opposite wall.
/// A second display faces the train from the back of the platform.
pub fn name_board(bart: bool, positive_x: bool) -> CookedBody {
    let [edge, h, width] = platform(bart, false);
    let mut s = Section::default();
    suspended_board(&mut s, edge, h);
    for (x, side) in [(-WALL, 1.), (edge + width, -1.)] {
        for z in [-1.7, 1.7] {
            s.block(
                Conduit,
                [x + side * 0.0115, h + 1.65, z],
                [0.023, 0.49, 0.13],
            );
        }
        board(&mut s, x + side * 0.078, h + 1.65, 4.2, &[side]);
    }
    s.finish(bart, positive_x)
}

/// Origin is the foot of the posts, on the platform or at surface level.
pub fn surface_board(positive_x: bool) -> CookedBody {
    let mut s = Section::default();
    for z in [-1.08, 1.08] {
        s.block(Steel, [0., 1.025, z], [0.054, 1.87, 0.054]);
        s.block(Dark, [0., 0.045, z], [0.16, 0.09, 0.16]);
        s.block(Conduit, [0., 0.16, z], [0.082, 0.14, 0.082]);
        s.block(Conduit, [0., 1.902, z], [0.072, 0.051, 0.096]);
        for x in [-0.058, 0.058] {
            s.block(Steel, [x, 0.097, z], [0.019, 0.014, 0.022]);
        }
    }
    board(&mut s, 0., 2.115, 2.52, &[-1., 1.]);
    s.finish(false, positive_x)
}

/// Append at a known material offset and give the board that offset as its
/// instance colour (low 24 bits). Seven rows of four five-bit glyphs fit
/// losslessly in seven floats. The eighth holds the whole string length.
/// This keeps every station name in the existing material buffer and uses
/// the same two board meshes across the network. See ag_rail_legend.
pub fn legend(name: &str) -> Vec<AgentMaterial> {
    let letters: Vec<_> = name.trim().chars().map(glyph).collect();
    let mut out = vec![AgentMaterial::default(); letters.len().div_ceil(4).max(1)];
    for (word, chunk) in out.iter_mut().zip(letters.chunks(4)) {
        let row = |y: usize| {
            chunk
                .iter()
                .enumerate()
                .map(|(i, g)| (g[y] as u32) << (5 * i))
                .sum::<u32>() as f32
        };
        word.base = [row(0), row(1), row(2), row(3)];
        word.emissive = [row(4), row(5), row(6), letters.len() as f32];
        word.layer = -1;
    }
    out
}

// An in-house matrix face in the format of the toll plaza's LED boards.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' | 'á' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' | 'é' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' | 'í' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' | 'ñ' => [17, 25, 25, 21, 19, 19, 17],
        'O' | 'ó' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' | 'ú' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 27, 17],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 2, 4, 4, 4],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        '-' | '–' | '—' => [0, 0, 0, 31, 0, 0, 0],
        '/' => [1, 1, 2, 4, 8, 16, 16],
        '&' => [12, 18, 18, 12, 21, 18, 13],
        '.' => [0, 0, 0, 0, 0, 6, 6],
        '’' | '\'' => [4, 4, 8, 0, 0, 0, 0],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_geometry_meets_the_existing_station() {
        let dims = eo_landmarks::subway::dimensions().unwrap();
        let get = |k: &str| dims.get(k).unwrap() as f32;
        assert_eq!(get("railTopAboveBed"), -BED);
        assert_eq!(get("trackCentreToWall"), WALL);
        assert_eq!(get("platformEdgeWarningWidth"), WARNING);
        for (bart, prefix) in [(true, "bart"), (false, "muni")] {
            let [edge, y, _] = platform(bart, false);
            assert_eq!(get(&format!("{prefix}PlatformAboveRail")), y);
            assert_eq!(
                get(&format!("{prefix}CarWidth")) * 0.5 + get("platformGap"),
                edge
            );
            let track = open_track(bart, false);
            let expected = Rail as u32 | if bart { 0 } else { MUNI_EMBEDDED };
            let rail = track
                .vertices
                .iter()
                .filter(|v| v.tag == expected && v.pos[1].abs() < 0.0001);
            let x = rail.map(|v| v.pos[0].abs()).fold(f32::INFINITY, f32::min);
            assert!((2. * x - get(&format!("{prefix}Gauge"))).abs() < 1e-5);
        }
    }

    #[test]
    fn rail_geometry_street_muni_matches_the_corridor_and_preserves_the_wire() {
        use eo_landmarks::tram;
        assert_eq!(MUNI_HEAD, tram::HEAD_M as f32);
        assert_eq!(MUNI_GROOVE, tram::GROOVE_M as f32);
        assert_eq!(MUNI_LIP, tram::KEEPER_LIP_M as f32);
        assert_eq!(MUNI_JOINT, tram::SEALANT_M as f32);
        assert_eq!(MUNI_FIELD, tram::FIELD_SHOULDER_M as f32);
        assert_eq!(MUNI_CORNER, tram::GAUGE_CORNER_M as f32);
        let track = open_track(false, false);
        assert!(
            track
                .vertices
                .iter()
                .all(|v| (v.tag & !MUNI_EMBEDDED) != Invert as u32
                    && (v.tag & !MUNI_EMBEDDED) != Ballast as u32)
        );
        for model in [&track, &surface(false, true, false)] {
            let marked = &model.vertices[..18 * 4];
            assert!(
                marked
                    .iter()
                    .all(|v| v.tag & MUNI_EMBEDDED != 0 && v.pos[1] <= 0.)
            );
            assert!(
                model.vertices[marked.len()..]
                    .iter()
                    .all(|v| v.tag & MUNI_EMBEDDED == 0)
            );
        }
        let direct = self::track(false, false, true);
        assert_eq!(track.max[1], direct.finish(false, true).max[1]);
        let grooves = track
            .vertices
            .chunks_exact(4)
            .filter(|q| q[0].pos[1] < 0. && q[0].normal[1] > 0)
            .collect::<Vec<_>>();
        assert_eq!(grooves.len(), 2);
        for q in grooves {
            assert_eq!(q[0].tag, MUNI_EMBEDDED | Dark as u32);
            assert!(((q[0].pos[0] - q[2].pos[0]).abs() - MUNI_GROOVE).abs() < 1e-5);
        }
    }

    #[test]
    fn rail_geometry_ballast_meets_grade_and_clips_rest_on_ties() {
        let bed = open_track(false, true);
        assert_eq!(bed.materials[Ballast as usize].params[3], 8.);
        let mut toes = 0;
        let mut ends = vec![];
        for face in bed.vertices.chunks_exact(4) {
            let v = face[0];
            if v.tag == Ballast as u32 {
                assert!(v.normal[1] > 0);
                toes += face
                    .iter()
                    .filter(|p| (p.pos[1] + CALTRAIN_RAIL_HEIGHT).abs() < 1e-5)
                    .count();
            }
            if v.tag == Concrete as u32 && v.normal[0] == 127 {
                assert!((2. * v.pos[0] - TIE_LENGTH).abs() < 1e-5);
                ends.push(v.pos[2]);
            }
        }
        assert_eq!(toes, 4);
        assert_eq!(ends.len(), TIES_PER_BAY);
        assert!(
            ends.windows(2)
                .all(|w| (w[1] - w[0] - 0.6096).abs() < 0.006)
        );
        let rails = bed
            .vertices
            .iter()
            .filter(|v| v.tag == Rail as u32 && v.pos[1] < -0.008);
        let inner = rails.map(|v| v.pos[0].abs()).fold(f32::INFINITY, f32::min);
        assert!((2. * inner - 1.435).abs() < 1e-5);
        assert!(
            !tunnel(false, true)
                .vertices
                .iter()
                .any(|v| v.tag == Ballast as u32)
        );
    }

    #[test]
    fn rail_geometry_is_bounded_and_faces_out_after_mirroring() {
        for (bart, caltrain) in [(true, false), (false, false), (false, true)] {
            for plus in [false, true] {
                for m in [
                    open_track(bart, caltrain),
                    tunnel(bart, caltrain),
                    tunnel_horizon(caltrain),
                    hall_horizon(bart, plus),
                    station(bart, plus),
                    surface(bart, plus, caltrain),
                    surface_board(plus),
                    name_board(bart, plus),
                    headwall(bart, plus),
                ] {
                    assert_eq!(m.opaque.len(), m.triangles as usize * 3);
                    assert!(m.triangles > 0);
                    assert!(m.min[2] >= -LENGTH / 2. && m.max[2] <= LENGTH / 2.);
                    for face in m.opaque.chunks_exact(3) {
                        let [a, b, c] = [0, 1, 2].map(|i| m.vertices[face[i] as usize]);
                        let normal =
                            Vec3::new(a.normal[0] as f32, a.normal[1] as f32, a.normal[2] as f32);
                        let p = Vec3::from(a.pos);
                        assert!(
                            (Vec3::from(b.pos) - p)
                                .cross(Vec3::from(c.pos) - p)
                                .dot(normal)
                                > 0.
                        );
                        assert!(((a.tag & !MUNI_EMBEDDED) as usize) < m.materials.len());
                    }
                }
            }
        }
    }

    #[test]
    fn rail_halls_keep_clear_paths_and_contact_wire_clearance() {
        for style in [
            Style::Metro,
            Style::Chinatown,
            Style::Central,
            Style::Market,
            Style::Civic,
            Style::Mission,
            Style::GlenPark,
        ] {
            let [edge, h, width] = platform(style.bart(), false);
            for plus in [false, true] {
                let hall = station_style(style, plus);
                assert!(hall.triangles < 3000);
                let mut floor = false;
                for v in &hall.vertices {
                    let [mut x, y, z] = v.pos;
                    if !plus {
                        x = -x;
                    }
                    assert!(z.abs() <= LENGTH * 0.5);
                    if v.tag == style.floor() as u32 && (y - h).abs() < 0.001 {
                        floor = true;
                    }
                    if y > h + 0.001 && y < h + 2.3 {
                        assert!(x < edge - 0.001 || x > edge + width - 1.55);
                    }
                    // The matching collector reaches 4.29 m, with the
                    // messenger centred 0.31 m above its contact wire.
                    if !style.bart() && x.abs() < 0.6 && y > 0.1 && y < 4.61 {
                        assert!(
                            matches!(v.tag, t if t == Steel as u32 || t == Dark as u32 || t == Oxide as u32)
                        );
                    }
                }
                assert!(floor);
            }
        }
    }

    #[test]
    fn rail_geometry_horizon_fills_only_the_inside_of_the_liner() {
        for tall in [false, true] {
            let cap = tunnel_horizon(tall);
            let mut area = 0.;
            for tri in cap.opaque.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|i| cap.vertices[tri[i] as usize]);
                for v in [a, b, c] {
                    assert_eq!(v.pos[2], LENGTH * 0.5);
                    assert_eq!(v.tag, Dark as u32);
                }
                let p = Vec3::from(a.pos);
                let n = (Vec3::from(b.pos) - p).cross(Vec3::from(c.pos) - p);
                assert!(n.z < 0., "a passenger must see the inside face");
                area -= 0.5 * n.z;
                let uv = |p: [u16; 2]| glam::Vec2::new(p[0] as f32, p[1] as f32);
                assert!((uv(b.uv) - uv(a.uv)).perp_dot(uv(c.uv) - uv(a.uv)) != 0.);
            }
            let arch = FACETS as f32 * 0.5 * WALL * WALL * (PI / FACETS as f32).sin();
            let wall = 2. * WALL * (crown(0, tall).y - BED);
            assert!((area - arch - wall).abs() < 0.0001);
            for i in 0..=FACETS {
                let p = crown(i, tall) + Vec3::Z * (LENGTH * 0.5);
                assert!(cap.vertices.iter().any(|v| v.pos == p.to_array()));
            }
        }
    }

    #[test]
    fn rail_geometry_arch_has_two_distinct_faces_clear_of_the_wire() {
        let m = headwall(false, true);
        let wire = open_track(false, false).max[1];
        let mut sides = [0; 2];
        for v in m.vertices.iter().filter(|v| v.pos[0].abs() < 0.02) {
            assert!(v.pos[1] > wire);
            if v.normal[2] != 0 {
                assert!(v.pos[2] * v.normal[2] as f32 > 0.);
                sides[(v.normal[2] > 0) as usize] += 1;
            }
        }
        assert!(sides.iter().all(|&n| n > 0));
    }

    #[test]
    fn rail_geometry_board_print_reads_left_to_right_on_both_platforms() {
        for plus in [false, true] {
            for m in [
                surface_board(plus),
                name_board(false, plus),
                name_board(true, plus),
            ] {
                let faces = m
                    .vertices
                    .chunks_exact(4)
                    .filter(|face| face[0].tag == Display as u32);
                let mut sides = [0; 2];
                for face in faces {
                    let tl = face.iter().find(|v| v.uv == [0, 0]).unwrap();
                    let br = face.iter().find(|v| v.uv == [u16::MAX; 2]).unwrap();
                    assert!(tl.pos[1] > br.pos[1]);
                    assert!((tl.pos[2] - br.pos[2]) * tl.normal[0] as f32 > 0.);
                    sides[(tl.normal[0] > 0) as usize] += 1;
                }
                assert_eq!(sides, [1, 1]);
            }
        }
    }

    #[test]
    fn rail_geometry_hanging_signs_face_both_platform_approaches() {
        for bart in [false, true] {
            let [edge, h, width] = platform(bart, false);
            for plus in [false, true] {
                let board = name_board(bart, plus);
                let mut sides = [0; 2];
                for face in board
                    .vertices
                    .chunks_exact(4)
                    .filter(|q| q[0].tag == Wayfinding as u32)
                {
                    let tl = face.iter().find(|v| v.uv == [0, 0]).unwrap();
                    let br = face.iter().find(|v| v.uv == [u16::MAX; 2]).unwrap();
                    assert!(tl.pos[1] > br.pos[1] && br.pos[1] >= h + 2.3);
                    assert!((br.pos[0] - tl.pos[0]) * tl.normal[2] as f32 > 0.);
                    assert!(face.iter().all(|v| (edge + WARNING..edge + width - 1.4).contains(&v.pos[0].abs())));
                    assert_eq!(board.materials[tl.tag as usize].params[3], 5.);
                    sides[(tl.normal[2] > 0) as usize] += 1;
                }
                assert_eq!(sides, [1, 1]);
                assert!((board.max[1] - HEIGHT).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn rail_geometry_tactile_and_floor_joints_are_flush_and_continuous() {
        let [edge, h, width] = platform(false, false);
        let mut s = Section::default();
        deck(&mut s, edge, h, width, false, Terrazzo);
        for lateral in [0.2, 0.72, 1.84, 3.1, 4.45] {
            let x = edge + lateral;
            let mut intervals = vec![];
            for q in s.0.vertices.chunks_exact(4) {
                if q[0].normal[1] <= 0 || (q[0].pos[1] - h).abs() > 1e-5 {
                    continue;
                }
                let [a, b] = [q[0].pos, q[2].pos];
                if (a[0].min(b[0])..a[0].max(b[0])).contains(&x) {
                    intervals.push((a[2].min(b[2]), a[2].max(b[2])));
                }
            }
            intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut last = -LENGTH * 0.5;
            assert!(intervals.len() > 1);
            for (start, end) in intervals {
                assert!((start - last).abs() < 1e-5);
                last = end;
            }
            assert!((last - LENGTH * 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn rail_geometry_legend_round_trips_across_word_boundaries() {
        let name = "4th & King / 16th St Mission";
        let words = legend(name);
        assert_eq!(words[0].emissive[3], name.len() as f32);
        for (i, c) in name.chars().enumerate() {
            let w = words[i / 4];
            for (r, v) in glyph(c).into_iter().enumerate() {
                let row = if r < 4 { w.base } else { w.emissive };
                assert_eq!((row[r % 4] as u32 >> ((i % 4) * 5)) & 31, v as u32);
            }
        }
        assert_eq!(legend("")[0].emissive[3], 0.);
    }
}
