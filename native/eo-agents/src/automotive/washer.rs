//! One moving accessory for the driven vehicle. All measurements are in body space
//! (+Y up, +Z forward). The workshop coupe parks on the glass. The rest
//! of the fleet uses the folding assembly.
use crate::library::Library;
use crate::vehicles::{
    CookedBody, M_ROLE_SHIFT, ROLE_CHROME, ROLE_GLASS, ROLE_GLASS_TINT, ROLE_TRIM,
    pack_normal_fine, role_of_flags,
};
use crate::{AgentMaterial, AgentVertex, CLASS_VEHICLE, GpuAgent};
use glam::{Vec2, Vec3};

pub const MODEL_NAME: &str = "windshield-washer";
const CENTER_MODEL: &str = "windshield-washer-center";

pub fn is_washer_model(name: &str) -> bool {
    matches!(name, MODEL_NAME | CENTER_MODEL)
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Mount {
    #[default]
    Folding,
    Center,
}

impl Mount {
    fn for_body(lib: &Library, id: u32) -> Self {
        if (lib.meta.workshop_id.as_deref() == Some("ginkgo-gt") && lib.model("localCoupe") == Some(id))
            || (lib.meta.workshop_id_for("ginkgo-gt") == Some("ginkgo-gt") && lib.model("ginkgo-gt") == Some(id))
        {
            Self::Center
        } else {
            Self::Folding
        }
    }

    fn duration(self) -> f32 {
        match self {
            Self::Center => CENTER - SPRAY,
            Self::Folding => DURATION,
        }
    }

    fn pose(self, t: f32) -> Pose {
        match self {
            Self::Center => Pose::at(SPRAY + t),
            Self::Folding => Pose::at(t),
        }
    }
}

const ROWS: usize = 33;
const COLS: usize = 65;
const DROPS: usize = 112;
const SPRAY: f32 = 2.;
const START: f32 = 3.2;
const FIRST: f32 = 3.6;
const SECOND: f32 = 4.4;
const CENTER: f32 = 4.8;
pub const DURATION: f32 = 8.0;

fn ease(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[derive(Clone, Copy)]
struct Pose {
    hatch: f32,
    lift: f32,
    fold: f32,
    reach: f32,
    travel: f32,
    time: f32,
}

impl Pose {
    fn at(t: f32) -> Self {
        let stroke = t.min(DURATION - t);
        let hatch = ease(stroke / 0.54);
        let lift = ease((stroke - 0.58) / 0.48);
        let fold = ease((stroke - 1.08) / 1.17);
        let reach = ease((stroke - 1.72) / 0.80);
        let travel = -ease((t - START) / (FIRST - START))
            + 2. * ease((t - FIRST) / (SECOND - FIRST))
            - ease((t - SECOND) / (CENTER - SECOND));
        Self {
            hatch,
            lift,
            fold,
            reach,
            travel,
            time: t,
        }
    }

    fn cleared(self, x: f32) -> bool {
        self.time >= SECOND
            || (self.time >= FIRST && x <= self.travel.max(0.))
            || (self.time >= START && self.time < FIRST && x >= self.travel && x <= 0.)
    }
}

// Sample the outer surface at startup. A horizontal cut through the centre of
// the car excludes the side windows and mirrors. Keep the nearest sheet when
// the windshield has inner and outer faces.
struct Screen {
    points: Vec<[Vec3; COLS]>,
    direction: f32,
    mount: Mount,
}

impl Screen {
    fn fit(lib: &Library, id: u32) -> Option<Self> {
        let model = lib.models.get(id as usize)?;
        if model.class != CLASS_VEHICLE {
            return None;
        }
        for slot in model.meshes {
            let Some(m) = lib.meshes.get(slot as usize) else {
                continue;
            };
            let first = m.glass_first as usize;
            let indices = lib.indices.get(first..first + m.glass_count as usize)?;
            let mut tris = Vec::new();
            for tri in indices.chunks_exact(3) {
                let vertex = |i: u32| &lib.vertices[(m.base_vertex + i as i32) as usize];
                let v = vertex(tri[0]);
                let mat = lib.materials.get((v.tag & 0xffff) as usize)?;
                if mat.flags & crate::F_GLASS == 0
                    && !matches!(role_of_flags(mat.flags), ROLE_GLASS | ROLE_GLASS_TINT)
                {
                    continue;
                }
                let t = [0, 1, 2].map(|k| Vec3::from(vertex(tri[k]).pos));
                let n = (t[1] - t[0]).cross(t[2] - t[0]).abs();
                if n.z < n.x * 0.65 || n.z <= 1e-10 || n.z < n.y * 0.14 {
                    continue;
                }
                if (t[0] + t[1] + t[2]).z / 3. < model.center[2] - 0.18 {
                    continue;
                }
                tris.push(t);
            }
            if let Some(mut screen) = Self::from_tris(&tris) {
                // The snow test at 0:24 shows the driver side clearing first.
                // https://www.youtube.com/watch?v=pVMY3tTGNx8&t=24s
                if lib
                    .meta
                    .driver_cabins
                    .get(&id)
                    .is_some_and(|cab| cab.seat[0] > 0.)
                {
                    screen.direction = -1.;
                }
                screen.mount = Mount::for_body(lib, id);
                return Some(screen);
            }
        }
        None
    }

    fn from_tris(tris: &[[Vec3; 3]]) -> Option<Self> {
        let (mut low, mut high, mut width) = (f32::INFINITY, f32::NEG_INFINITY, 0f32);
        for t in tris {
            let lo = t[0].min(t[1]).min(t[2]);
            let hi = t[0].max(t[1]).max(t[2]);
            if lo.x < 0.08 && hi.x > -0.08 {
                low = low.min(lo.y);
                high = high.max(hi.y);
            }
            width = width.max(hi.x.abs()).max(lo.x.abs());
        }
        if high - low < 0.16 || width < 0.25 {
            return None;
        }
        // Rasterise once in XY. This handles wraparound glass, tapered top
        // corners, and different slopes without a model-name table.
        let sx = (COLS - 1) as f32 / (2. * width);
        let sy = (ROWS - 1) as f32 / ((high - low) * 0.90);
        let y0 = low + (high - low) * 0.05;
        let mut depth = vec![[f32::NEG_INFINITY; COLS]; ROWS];
        for &[a, b, c] in tris {
            let xy = |p: Vec3| Vec2::new((p.x + width) * sx, (p.y - y0) * sy);
            let p = xy(a);
            let q = xy(b);
            let r = xy(c);
            let lo = p.min(q).min(r).ceil();
            let hi = p.max(q).max(r).floor();
            let u = q - p;
            let v = r - p;
            let det = u.perp_dot(v);
            if det.abs() < 1e-8 {
                continue;
            }
            for j in lo.y as usize..(hi.y + 1.).min(ROWS as f32) as usize {
                for i in lo.x as usize..(hi.x + 1.).min(COLS as f32) as usize {
                    let d = Vec2::new(i as f32, j as f32) - p;
                    let k = d.perp_dot(v) / det;
                    let l = u.perp_dot(d) / det;
                    if k.min(l).min(1. - k - l) >= -1e-4 {
                        depth[j][i] = depth[j][i].max(a.z + k * (b.z - a.z) + l * (c.z - a.z));
                    }
                }
            }
        }
        let mut points: Vec<[Vec3; COLS]> = Vec::new();
        for (j, row) in depth.iter_mut().enumerate() {
            // Bridge a narrow centre seam, never a missing pane.
            for i in 1..COLS - 1 {
                if !row[i].is_finite() {
                    row[i] = (row[i - 1] + row[i + 1]) * 0.5;
                }
            }
            let mut span = 0;
            let mid = COLS / 2;
            while span <= mid && row[mid - span].is_finite() && row[mid + span].is_finite() {
                span += 1;
            }
            if span < 5 {
                continue;
            }
            let half = (span - 1) as f32 * 0.91;
            points.push(std::array::from_fn(|i| {
                let x = (i as f32 / mid as f32 - 1.) * half;
                let col = x + mid as f32;
                let k = col.floor() as usize;
                let z = row[k] + (row[k + 1] - row[k]) * (col - k as f32);
                Vec3::new(x / sx, y0 + j as f32 / sy, z)
            }));
        }
        if points.len() < ROWS / 2 {
            return None;
        }
        // Run the blade down a meridian at fixed lateral offset. Shorten it
        // near the A-pillars where a full-height blade would cross onto paint.
        let raw = Self {
            points,
            direction: 1.,
            mount: Mount::Folding,
        };
        let last = raw.points.len() - 1;
        let mid = last / 2;
        let widths: Vec<_> = raw.points.iter().map(|row| row[COLS - 1].x).collect();
        let reach = widths[last / 4..=last * 2 / 3]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
            * 0.995;
        let mut points = raw.points.clone();
        for i in 0..COLS {
            let x = reach * (i as f32 / (COLS / 2) as f32 - 1.);
            let edge = |step: isize| {
                let mut k = mid;
                while let Some(next) = k.checked_add_signed(step).filter(|&j| j <= last) {
                    if widths[next] < x.abs() {
                        let f = (widths[k] - x.abs()) / (widths[k] - widths[next]);
                        return k as f32 + step as f32 * f;
                    }
                    k = next;
                }
                k as f32
            };
            let (lo, hi) = (edge(-1), edge(1));
            for (j, row) in points.iter_mut().enumerate() {
                let h = lo + (hi - lo) * j as f32 / last as f32;
                let a = (h as usize).min(last - 1);
                let w = widths[a] + (widths[a + 1] - widths[a]) * (h - a as f32);
                row[i] = raw.surface(x / w, h / last as f32);
                row[i].x = x;
            }
        }
        Some(Self {
            points,
            direction: 1.,
            mount: Mount::Folding,
        })
    }

    fn surface(&self, x: f32, y: f32) -> Vec3 {
        let u = (x.clamp(-1., 1.) + 1.) * (COLS / 2) as f32;
        let v = y.clamp(0., 1.) * (self.points.len() - 1) as f32;
        let i = (u as usize).min(COLS - 2);
        let j = (v as usize).min(self.points.len() - 2);
        let cut = |k: usize| self.points[k][i].lerp(self.points[k][i + 1], u - i as f32);
        cut(j).lerp(cut(j + 1), v - j as f32)
    }

    fn at(&self, x: f32, y: f32, h: f32) -> Vec3 {
        let dx = self.surface(x + 0.025, y) - self.surface(x - 0.025, y);
        let dy = self.surface(x, y + 0.025) - self.surface(x, y - 0.025);
        self.surface(x, y) + dx.cross(dy).normalize_or_zero() * h
    }
}

// Hagerty's high-angle Tourbillon reference shows one upright, centreline
// blade ending just below the roof. The retracting cowl and stroke are our
// own. Fit the swept sector to each windshield in its local tangent plane.
// https://www.hagerty.co.uk/articles/bugattis-tourbillon-is-a-masterclass-in-design-execution/
struct Sweep<'a> {
    screen: &'a Screen,
    origin: Vec3,
    up: Vec3,
    normal: Vec3,
    width: f32,
    inner: f32,
    outer: f32,
    angle: f32,
}

impl<'a> Sweep<'a> {
    fn fit(screen: &'a Screen) -> Self {
        let bottom = screen.surface(0., 0.);
        let top = screen.surface(0., 0.96);
        let slope = (top - bottom).normalize();
        // Centreline ray cast on Ginkgo's cowl, behind the end of the hood strip.
        // Blender world (0, -1.280, 0.87259), converted to vehicle space.
        let origin = match screen.mount {
            Mount::Center => Vec3::new(0., 0.87259, 1.280),
            Mount::Folding => bottom - slope * 0.1,
        };
        let up = (top - origin).normalize();
        let normal = Vec3::X.cross(up).normalize();
        let width = screen.surface(1., 0.5).x;
        let outer = (top - origin).dot(up);
        // Stop before the pillar and keep the heel above the lower seal.
        let inner = (screen.surface(0., 0.08) - origin).dot(up);
        let angle = (width / outer)
            .clamp(0., 1.)
            .asin()
            .min(((bottom - origin).dot(up) / inner).clamp(0., 1.).acos());
        // A tapered A-pillar can intercept the tip before it reaches
        // maximum width. Stop the spindle there instead of shortening the
        // blade. Use the shallower side to keep both strokes symmetric.
        let fits = |a: f32| {
            let (sin, cos) = a.sin_cos();
            [-1., 1.].into_iter().all(|side| {
                let edge = screen.surface(side * outer * sin / width, 1.);
                (edge - origin).dot(up) >= outer * cos
            })
        };
        let mut limit = 0.;
        for i in 1..=COLS / 2 {
            let mut next = angle * (i as f32 / (COLS / 2) as f32);
            if !fits(next) {
                for _ in 0..10 {
                    let mid = (next + limit) * 0.5;
                    if fits(mid) {
                        limit = mid;
                    } else {
                        next = mid;
                    }
                }
                break;
            }
            limit = next;
        }
        Self {
            screen,
            origin,
            up,
            normal,
            width,
            inner,
            outer,
            angle: limit,
        }
    }

    // Invert the slope at this lateral station. The side columns can be
    // much shorter and more steeply raked than the centre of the same pane.
    fn point(&self, travel: f32, fraction: f32, height: f32) -> Vec3 {
        let (sin, cos) = (travel * self.angle).sin_cos();
        let r = self.inner + (self.outer - self.inner) * fraction;
        let x = r * sin / self.width;
        let mut lo = 0.;
        let mut hi = 1.;
        for _ in 0..14 {
            let mid = (lo + hi) * 0.5;
            let d = (self.screen.surface(x, mid) - self.origin).dot(self.up);
            if d < r * cos {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.screen.at(x, (lo + hi) * 0.5, height)
    }
}

// The first pass writes the fixed topology. During a wash only positions,
// normals and UVs in this small vertex range are uploaded.
struct Geometry<'a> {
    verts: &'a mut Vec<AgentVertex>,
    indices: Option<&'a mut Vec<u32>>,
    material: u32,
}

impl Geometry<'_> {
    fn vertex(&mut self, p: Vec3, n: Vec3, uv: [u16; 2], slot: u32) {
        self.verts.push(AgentVertex {
            pos: p.to_array(),
            normal: pack_normal_fine(n),
            uv,
            tag: crate::tag(self.material + slot, 0),
            ..Default::default()
        });
    }

    fn rod(&mut self, a: Vec3, b: Vec3, radius: f32, slot: u32) {
        self.tube(&[a, b], radius, slot);
    }

    fn tube(&mut self, path: &[Vec3], radius: f32, slot: u32) {
        let first = self.verts.len() as u32;
        let last = path.len() - 1;
        let mut u = Vec3::X;
        for (j, &point) in path.iter().enumerate() {
            let axis = path[(j + 1).min(last)] - path[j.saturating_sub(1)];
            let t = axis.try_normalize().unwrap_or(Vec3::Y);
            u = (u - t * u.dot(t))
                .try_normalize()
                .unwrap_or_else(|| t.any_orthonormal_vector());
            let v = t.cross(u);
            for i in 0..=8 {
                let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                let n = u * c + v * s;
                self.vertex(
                    point + n * radius,
                    n,
                    [(i * 8191) as u16, (j * 65535 / last) as u16],
                    slot,
                );
                if i < 8
                    && j < last
                    && let Some(idx) = &mut self.indices
                {
                    let k = first + j as u32 * 9 + i;
                    idx.extend([k, k + 1, k + 9, k + 9, k + 1, k + 10]);
                }
            }
        }
        for (j, sign) in [(0, -1.), (last, 1.)] {
            let cap = self.verts.len() as u32;
            let tangent = (path[j] - path[if j == 0 { 1 } else { last - 1 }])
                .try_normalize()
                .unwrap_or(Vec3::Y * sign);
            for i in 0..8 {
                let p = self.verts[first as usize + j * 9 + i].pos;
                let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                self.vertex(
                    Vec3::from(p),
                    tangent,
                    [(32768. + 32000. * c) as u16, (32768. + 32000. * s) as u16],
                    slot,
                );
            }
            if let Some(idx) = &mut self.indices {
                for i in 1..7 {
                    let k = cap + i;
                    idx.extend(if j == 0 {
                        [cap, k + 1, k]
                    } else {
                        [cap, k, k + 1]
                    });
                }
            }
        }
    }

    fn bead(&mut self, p: Vec3, size: f32, slot: u32) {
        let k = self.verts.len() as u32;
        for (normal, uv) in [
            (Vec3::X, [65000, 32000]),
            (Vec3::Y, [32000, 65000]),
            (Vec3::NEG_X, [0, 32000]),
            (Vec3::NEG_Y, [32000, 0]),
            (Vec3::Z, [32000, 32000]),
            (Vec3::NEG_Z, [32000, 32000]),
        ] {
            self.vertex(p + normal * size, normal, uv, slot);
        }
        if let Some(ids) = &mut self.indices {
            for i in 0..4 {
                let j = k + (i + 1) % 4;
                ids.extend([k + 4, k + i, j, k + 5, j, k + i]);
            }
        }
    }

    // A bevelled, hinged metal cover. The local X axis is the hinge line.
    fn plate(
        &mut self,
        origin: Vec3,
        up: Vec3,
        normal: Vec3,
        half: f32,
        depth: f32,
        thickness: f32,
        slot: u32,
    ) {
        let start = self.verts.len() as u32;
        let ring = [
            (-1., 0.01),
            (-0.96, 0.),
            (0.96, 0.),
            (1., 0.01),
            (1., 0.95),
            (0.965, 1.),
            (-0.965, 1.),
            (-1., 0.95),
        ];
        for (k, (inset, h)) in [(0., 0.), (0., thickness * 0.70), (0.002, thickness)]
            .into_iter()
            .enumerate()
        {
            for (x, y) in ring {
                let p = origin
                    + Vec3::X * x * (half - inset)
                    + up * (inset + y * (depth - 2. * inset))
                    + normal * h;
                let edge = Vec3::X * x * 0.25 + up * (y - 0.5);
                let n = match k {
                    0 => edge.normalize(),
                    1 => (normal * 0.65 + edge).normalize(),
                    _ => normal,
                };
                self.vertex(
                    p,
                    n,
                    [
                        ((x + 1.) * 31000. + 1500.) as u16,
                        (y * 62000. + 1000. + 700. * k as f32) as u16,
                    ],
                    slot,
                );
            }
        }
        if let Some(idx) = &mut self.indices {
            for i in 0..8 {
                for k in [start, start + 8] {
                    let a = k + i;
                    let b = k + (i + 1) % 8;
                    idx.extend([a, b, b + 8, a, b + 8, a + 8]);
                }
            }
            for i in 1..7 {
                idx.extend([
                    start,
                    start + i + 1,
                    start + i,
                    start + 16,
                    start + 16 + i,
                    start + 17 + i,
                ]);
            }
        }
    }

    fn center_arm(&mut self, sweep: &Sweep<'_>, x: f32) {
        // Only the round spindle seal, pivot and spring arm are above the cowl.
        // The pivot is fixed. The saddle follows the blade's pressure centre.
        let base = sweep.origin;
        let n = sweep.normal;
        let pivot = base + n * 0.021;
        self.rod(base - n * 0.009, base + n * 0.007, 0.016, 0);
        self.rod(base + n * 0.006, pivot + n * 0.004, 0.012, 0);
        self.rod(pivot + n * 0.004, pivot + n * 0.0055, 0.006, 1);
        let saddle = sweep.point(x, 0.46, 0.027);
        let spring = pivot.lerp(saddle, 0.23) + n * 0.008;
        let bow = pivot.lerp(saddle, 0.52) + n * 0.012;
        self.rod(pivot, spring, 0.009, 0);
        self.tube(&[spring, bow, saddle], 0.006, 0);
        self.rod(saddle, sweep.point(x, 0.46, 0.010), 0.007, 0);
        let across = n.cross(saddle - pivot).normalize_or_zero();
        self.rod(saddle - across * 0.009, saddle + across * 0.009, 0.005, 0);
    }

    fn folding_arm(&mut self, sweep: &Sweep<'_>, x: f32, p: Pose) -> (Vec3, Vec3) {
        let up = sweep.up;
        let normal = sweep.normal;
        let c = sweep.origin - normal * 0.023;
        let front = c - up * 0.039;
        // Recess the cassette below the base of the pane. Only the seal,
        // rolled lip and cover project above the skin when parked.
        self.plate(front - normal * 0.008, up, normal, 0.128, 0.078, 0.010, 0);
        for sign in [-1., 1.] {
            self.plate(
                front + Vec3::X * (sign * 0.125),
                up,
                normal,
                0.004,
                0.078,
                0.035,
                0,
            );
        }
        self.plate(front, up, normal, 0.125, 0.005, 0.035, 0);
        self.plate(front + up * 0.073, up, normal, 0.125, 0.005, 0.035, 0);
        let hinge = front + up * 0.005 + normal * 0.035;
        let (sn, cs) = (p.hatch * 1.85).sin_cos();
        let door_up = up * cs + normal * sn;
        let door_out = normal * cs - up * sn;
        self.plate(hinge, door_up, door_out, 0.121, 0.068, 0.005, 0);
        self.rod(hinge - Vec3::X * 0.114, hinge + Vec3::X * 0.114, 0.0025, 1);
        let lip = hinge + door_up * 0.064 + door_out * 0.005;
        self.rod(lip - Vec3::X * 0.102, lip + Vec3::X * 0.102, 0.0008, 1);

        // The lift clears the cover. A spring-loaded wrist then seats the
        // beam on the glass before the spindle begins its return stroke.
        let axle = c - up * 0.014;
        let pivot = axle + normal * (0.016 + 0.055 * p.lift - 0.018 * p.reach);
        self.rod(axle, pivot, 0.012, 0);
        self.rod(pivot - normal * 0.005, pivot + normal * 0.007, 0.0125, 0);
        self.rod(pivot + normal * 0.007, pivot + normal * 0.009, 0.007, 1);
        let (sa, ca) = (p.fold * std::f32::consts::FRAC_PI_2).sin_cos();
        let across = Vec3::X * ca + up * sa;
        let wrist0 = pivot + up * (0.027 + 0.257 * sa) + normal * (0.004 + 0.026 * p.lift);
        let wrist = wrist0.lerp(sweep.point(x, 0.46, 0.031), p.reach);
        let elbow = pivot.lerp(wrist, 0.5) - Vec3::X * (0.098 * ca) + normal * (0.024 * sa);
        for (a, b, rad) in [(pivot, elbow, 0.008), (elbow, wrist, 0.006)] {
            let sleeve = a.lerp(b, 0.54);
            self.rod(a, sleeve, rad + 0.001, 0);
            self.rod(sleeve, b, rad, 0);
            let collar = (b - a).normalize_or_zero() * 0.002;
            self.rod(sleeve - collar, sleeve + collar, rad + 0.0013, 1);
        }
        for (at, radius) in [(elbow, 0.010), (wrist, 0.009)] {
            self.rod(at - normal * 0.007, at + normal * 0.007, radius, 0);
            self.rod(at + normal * 0.007, at + normal * 0.008, radius * 0.59, 1);
        }
        let knuckle = wrist0 - normal * (0.002 + 0.017 * p.lift);
        self.rod(
            wrist,
            knuckle.lerp(sweep.point(x, 0.46, 0.010), p.reach),
            0.007,
            0,
        );
        (knuckle, across)
    }

    fn pose(&mut self, s: &Screen, p: Pose) {
        let sweep = Sweep::fit(s);
        let x = p.travel * s.direction;
        let folded = match s.mount {
            Mount::Center => {
                self.center_arm(&sweep, x);
                None
            }
            Mount::Folding => Some(self.folding_arm(&sweep, x, p)),
        };
        // Narrow wiping edge, flexible carrier and a satin spring spine.
        for (height, radius, slot) in [(0.003, 0.003, 0), (0.010, 0.0055, 0), (0.015, 0.0015, 1)] {
            let path: [Vec3; 25] = std::array::from_fn(|i| {
                let f = i as f32 / 24.;
                let contact = sweep.point(x, f, height);
                if let Some((knuckle, across)) = folded {
                    let parked =
                        knuckle + across * ((f - 0.46) * 0.202) + sweep.normal * (height - 0.010);
                    parked.lerp(contact, p.reach)
                } else {
                    contact
                }
            });
            self.tube(&path, radius, slot);
        }
        for i in 0..DROPS {
            let (pos, radius) = spray(&sweep, p, i);
            self.bead(pos, radius, 2);
        }
    }
}

fn spray(sweep: &Sweep<'_>, p: Pose, i: usize) -> (Vec3, f32) {
    let side = if i % 2 == 0 { -1. } else { 1. };
    // Independent repeatable scatter for impact positions, flight and size.
    let random = |salt: u32| {
        let mut n = (i as u32).wrapping_mul(0x9e3779b9) ^ salt;
        n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
        n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
        (n ^ (n >> 16)) as f32 / u32::MAX as f32
    };
    let x = side * (0.02 + 0.91 * random(71));
    let y = 0.14 + 0.77 * random(29);
    let from = sweep.screen.at(side * 0.39, 0., 0.009);
    let to = sweep.point(x, y, 0.002);
    let flight = (p.time - SPRAY - 0.40 * random(43)) / (0.18 + 0.12 * y);
    if flight <= 0. || p.cleared(x * sweep.screen.direction) {
        return (from, 0.);
    }
    let f = flight.min(1.);
    let loft = Vec3::new(0., 0.13, 0.12) * 4. * f * (1. - f);
    (from.lerp(to, f) + loft, 0.0014 + 0.0024 * random(13))
}

#[derive(Clone, Copy, Default)]
struct Accessory {
    model: u32,
    first: usize,
    material: u32,
}

#[derive(Default)]
pub struct Washer {
    screens: std::collections::BTreeMap<u32, Screen>,
    layouts: [Accessory; 2],
    first: usize,
    vertices: Vec<AgentVertex>,
    active: Option<(usize, f32)>,
    parked: Option<usize>,
    parked_model: Option<u32>,
}

impl Washer {
    pub fn install(&mut self, lib: &mut Library) {
        *self = Self::default();
        for &id in lib.meta.vehicle_models.values() {
            if let Some(s) = Screen::fit(lib, id) {
                self.screens.insert(id, s);
            }
        }
        // Each mount has its own index buffer range. No hidden or collapsed
        // housing triangles are ever submitted for a centre-parked blade.
        let templates = [Mount::Folding, Mount::Center]
            .map(|mount| self.screens.values().find(|screen| screen.mount == mount));
        let count = templates.iter().flatten().count();
        if lib.meshes.len() + count > 511 || lib.materials.len() + 3 * count > 65536 {
            self.screens.clear();
            return;
        }
        for screen in templates.into_iter().flatten() {
            let name = match screen.mount {
                Mount::Folding => MODEL_NAME,
                Mount::Center => CENTER_MODEL,
            };
            let body = Self::template(screen);
            self.layouts[screen.mount as usize] = Accessory {
                first: lib.vertices.len(),
                material: lib.materials.len() as u32,
                model: lib.append_static_body(&body, name, 2.),
            };
            self.vertices.reserve(body.vertices.len());
        }
        self.first = self.layouts[Mount::Folding as usize].first;
    }

    fn template(screen: &Screen) -> CookedBody {
        let finish = |color, rough, metal, role| AgentMaterial {
            base: color,
            params: [rough, metal, 0., 0.],
            layer: -1,
            flags: role << M_ROLE_SHIFT,
            ..Default::default()
        };
        let mut body = CookedBody {
            min: [-1., 0., -1.],
            max: [1., 2.8, 3.],
            materials: vec![
                finish([0.032, 0.035, 0.04, 1.], 0.39, 0., ROLE_TRIM),
                finish([0.24, 0.26, 0.28, 1.], 0.23, 0.92, ROLE_CHROME),
                AgentMaterial {
                    base: [0.41, 0.59, 0.67, 0.56],
                    params: [0.08, 0., 0., 0.],
                    flags: crate::F_BLEND,
                    layer: -1,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        Geometry {
            verts: &mut body.vertices,
            indices: Some(&mut body.opaque),
            material: 0,
        }
        .pose(screen, screen.mount.pose(0.));
        body.glass = body.opaque.split_off(body.opaque.len() - DROPS * 24);
        body.triangles = ((body.opaque.len() + body.glass.len()) / 3) as u32;
        body
    }

    pub fn start(&mut self, car: usize) {
        if self.active.is_none() {
            self.active = Some((car, 0.));
        }
    }

    pub fn advance(&mut self, dt: f64, cars: &[(usize, usize)], out: &mut Vec<GpuAgent>) {
        self.vertices.clear();
        let Some((car, time)) = self.active else {
            if let Some(car) = self.parked {
                self.draw_parked(car, cars, out);
            }
            return;
        };
        let time = time + dt.max(0.) as f32;
        self.active = None;
        let Some(&(_, index)) = cars.iter().find(|&&(k, _)| k == car) else {
            return;
        };
        let body = out[index];
        let Some(screen) = self.screens.get(&body.model) else {
            return;
        };
        if time >= screen.mount.duration() {
            self.parked = Some(car);
            self.draw_parked(car, cars, out);
            return;
        }
        if let Some(a) = self.sample(body, time) {
            out.push(a);
            self.active = Some((car, time));
        }
    }

    pub fn select(&mut self, car: usize) {
        if self.active.is_none() {
            self.parked = Some(car);
        }
    }

    fn draw_parked(&mut self, car: usize, cars: &[(usize, usize)], out: &mut Vec<GpuAgent>) {
        let Some(&(_, index)) = cars.iter().find(|&&(k, _)| k == car) else {
            return;
        };
        let body = out[index];
        if self.parked_model == Some(body.model) {
            out.push(self.instance(body));
        } else if let Some(a) = self.sample(body, 0.) {
            out.push(a);
            self.parked_model = Some(body.model);
        }
    }

    pub fn parks_on_glass(&self, model: u32) -> bool {
        self.screens
            .get(&model)
            .is_some_and(|s| s.mount == Mount::Center)
    }

    pub fn sample(&mut self, car: GpuAgent, time: f32) -> Option<GpuAgent> {
        self.vertices.clear();
        self.parked_model = None;
        if !time.is_finite() || time < 0. {
            return None;
        }
        let s = self.screens.get(&car.model)?;
        let layout = self.layouts[s.mount as usize];
        self.first = layout.first;
        Geometry {
            verts: &mut self.vertices,
            indices: None,
            material: layout.material,
        }
        .pose(s, s.mount.pose(time));
        Some(self.instance(car))
    }
    fn instance(&self, car: GpuAgent) -> GpuAgent {
        GpuAgent {
            model: self.layouts[self.screens[&car.model].mount as usize].model,
            pos: car.pos,
            rot: car.rot,
            scale: car.scale,
            flags: car.flags & crate::AGENT_PLAYER,
            color: u32::MAX,
            ..Default::default()
        }
    }

    pub fn upload(&self) -> (usize, &[AgentVertex]) {
        (self.first, &self.vertices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{AgentsJs, read_verified};
    use crate::library::CookOptions;
    use crate::vehicles::{LampColours, cook_fleet};

    #[test]
    fn washer_follows_the_fleet_glass() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut studio = AgentsJs::load_fleet(true).unwrap();
        studio.apply_studio_cars().unwrap();
        let mut checked = std::collections::BTreeSet::new();
        let mut failed = vec![];
        for js in [
            AgentsJs::load_fleet(false).unwrap(),
            AgentsJs::load_fleet(true).unwrap(),
            studio,
        ] {
            let lamps = LampColours::from_js(&js);
            for (id, vehicle) in &js.vehicles {
                let asset = vehicle.lods[0].asset();
                if !checked.insert(asset.url.clone()) {
                    continue;
                }
                let bytes = match read_verified(&repo, &asset) {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        failed.push(format!("{}: {e}", asset.url));
                        continue;
                    }
                };
                let opts = CookOptions {
                    car_materials: checked.len() % 2 == 0,
                    windshield_washer: true,
                    ..Default::default()
                };
                let body = cook_fleet(
                    &bytes,
                    &lamps,
                    opts,
                    asset.path(&repo).parent().unwrap(),
                    &mut vec![],
                )
                .unwrap();
                let mut lib = Library::default();
                let model = lib.append_static_body(&body, id, 1.);
                let Some(s) = Screen::fit(&lib, model) else {
                    failed.push(asset.url.clone());
                    continue;
                };
                let mid = s.surface(0., 0.5);
                let width = s.surface(1., 0.5).x - s.surface(-1., 0.5).x;
                if !mid.is_finite()
                    || width < 0.45
                    || mid.z < 0.
                    || s.surface(0., 1.).y <= s.surface(0., 0.).y
                {
                    failed.push(format!("{}: {:?} width {width}", asset.url, mid));
                }
            }
        }
        println!(
            "REPORT washer fleet {} bodies, exceptions {:?}",
            checked.len(),
            failed
        );
        assert!(!checked.is_empty() && failed.is_empty(), "{failed:?}");
    }

    fn fixture() -> (Library, Washer, GpuAgent) {
        let mut lib = Library::default();
        let mut body = CookedBody::default();
        body.materials.push(AgentMaterial {
            flags: crate::F_GLASS,
            ..Default::default()
        });
        for [x, y, z] in [
            [-0.8, 1., 1.3],
            [0.8, 1., 1.3],
            [0.65, 1.6, 0.55],
            [-0.65, 1.6, 0.55],
        ] {
            body.vertices.push(AgentVertex {
                pos: [x, y, z],
                ..Default::default()
            });
        }
        body.glass = vec![0, 1, 2, 0, 2, 3];
        let model = lib.append_static_body(&body, "test car", 2.);
        lib.meta.vehicle_models.insert("test car".into(), model);
        let mut w = Washer::default();
        w.install(&mut lib);
        (
            lib,
            w,
            GpuAgent {
                model,
                pos: [3., 5., 7.],
                rot: [0., 0., 0., 1.],
                scale: 1.,
                ..Default::default()
            },
        )
    }

    #[test]
    fn washer_replaces_only_front_blades_and_preserves_cage_indices() {
        let js = AgentsJs::load_fleet(true).unwrap();
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let lamps = LampColours::from_js(&js);
        let asset = js.vehicles["compactHatch"].lods[0].asset();
        let bytes = read_verified(&repo, &asset).unwrap();
        let doc = gltf::Gltf::from_slice(&bytes).unwrap();
        let cook = |enabled| {
            cook_fleet(
                &bytes,
                &lamps,
                CookOptions {
                    windshield_washer: enabled,
                    ..Default::default()
                },
                asset.path(&repo).parent().unwrap(),
                &mut vec![],
            )
            .unwrap()
        };
        let stock = cook(false);
        let clean = cook(true);
        assert_eq!(stock.prims, clean.prims);
        assert_eq!(stock.vertices.len(), clean.vertices.len());
        let mut found = [false; 2];
        for &[node, _, base, len] in &stock.prims {
            let name = doc.nodes().nth(node as usize).unwrap().name().unwrap_or("");
            let rear = match name {
                "Wiper_Assembly" => false,
                "RearWiper_Assembly" => true,
                _ => continue,
            };
            found[rear as usize] = true;
            let drawn = |b: &CookedBody| {
                b.opaque
                    .iter()
                    .chain(&b.glass)
                    .any(|i| (base..base + len).contains(i))
            };
            assert!(drawn(&stock));
            assert_eq!(drawn(&clean), rear);
        }
        assert_eq!(found, [true, true]);
    }

    #[test]
    fn washer_attaches_to_each_loaded_car_in_body_space() {
        use crate::library::PeopleSource;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut lib = Library::load_opts(
            &repo,
            None,
            &PeopleSource::Off,
            CookOptions {
                fleet_v4: true,
                windshield_washer: true,
                car_materials: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut w = Washer::default();
        w.install(&mut lib);
        let catalog = AgentsJs::load_fleet(true).unwrap();
        let mut count = 0;
        let mut missing = Vec::new();
        for (name, &model) in &lib.meta.vehicle_models {
            if !catalog.vehicles.contains_key(name) {
                continue;
            }
            let car = GpuAgent {
                model,
                pos: [1., 2., 3.],
                rot: [0., 1., 0., 0.],
                scale: 1.,
                ..Default::default()
            };
            if let Some(arm) = w.sample(car, 1.50) {
                assert_eq!(arm.pos, car.pos);
                assert_eq!(arm.rot, car.rot);
                assert_ne!(arm.model, model);
                assert_eq!(w.first + w.vertices.len(), lib.vertices.len());
                count += 1;
            } else {
                missing.push(name);
            }
        }
        println!("REPORT fitted {count} loaded car bodies, unsupported {missing:?}");
        assert!(count > 0 && missing.is_empty(), "{missing:?}");
    }

    #[test]
    fn washer_center_park_has_no_housing_and_never_folds() {
        let (mut lib, mut w, car) = fixture();
        let fleet = lib.models.len() as u32;
        let copy = lib.models[car.model as usize].clone();
        lib.models.push(copy);
        lib.meta.model_names.push("other car".into());
        lib.meta.vehicle_models.insert("other car".into(), fleet);
        lib.meta
            .vehicle_models
            .insert("localCoupe".into(), car.model);
        lib.meta.workshop_id = Some("ginkgo-gt".into());
        w.install(&mut lib);
        assert!(w.parks_on_glass(car.model));
        assert!(!w.parks_on_glass(fleet));
        let other = w
            .sample(
                GpuAgent {
                    model: fleet,
                    ..car
                },
                0.,
            )
            .unwrap();
        let upright = w.sample(car, 0.).unwrap();
        assert_ne!(other.model, upright.model);
        let (offset, parked) = w.upload();
        let parked = parked.to_vec();
        let solid = parked.len() - DROPS * 6;
        let upper = |vs: &[AgentVertex]| vs[..solid].iter().map(|v| v.pos[1]).fold(0., f32::max);
        // A circular pivot and one narrow spine. No tray or cover at its foot.
        assert!(parked[..solid].iter().all(|v| v.pos[0].abs() < 0.02));
        assert!(upper(&parked) > 1.5);
        let mut prev = parked.clone();
        for step in 1..=360 {
            w.sample(car, step as f32 / 120.).unwrap();
            let (base, vertices) = w.upload();
            assert_eq!((base, vertices.len()), (offset, parked.len()));
            assert!(upper(vertices) > 1.2);
            assert!(
                vertices[..solid]
                    .iter()
                    .zip(&prev)
                    .all(|(a, b)| Vec3::from(a.pos).distance(Vec3::from(b.pos)) < 0.05)
            );
            prev.copy_from_slice(vertices);
        }
        assert_eq!(prev, parked);
        let mut out = vec![car];
        w.start(0);
        w.advance(1.6, &[(0, 0)], &mut out);
        assert!(w.upload().1[..solid].iter().any(|v| v.pos[0].abs() > 0.4));
        w.advance(1.3, &[(0, 0)], &mut out);
        assert_eq!(w.upload().1, parked);
        w.advance(0.01, &[(0, 0)], &mut out);
        assert!(w.upload().1.is_empty());
        assert_eq!(out.last().unwrap().model, upright.model);
    }

    #[test]
    fn washer_pivots_on_the_spine_and_retraces_its_arc() {
        let (_, w, car) = fixture();
        let screen = &w.screens[&car.model];
        let arc = Sweep::fit(screen);
        // On a flat pane the lip contacts the glass along a radius,
        // whichever way the spindle turns. A sliding vertical bar fails this.
        let center = arc.point(0., 1., 0.);
        assert!(center.x.abs() < 0.0001);
        assert!(center.distance(screen.surface(0., 1.)) < 0.05);
        for i in -16..=16 {
            let travel = i as f32 / 16.;
            let heel = arc.point(travel, 0., 0.) - arc.origin;
            let tip = arc.point(travel, 1., 0.) - arc.origin;
            assert!((tip.length() - arc.outer).abs() < 0.0002);
            assert!(tip.cross(heel).length() < 0.0002);
            assert!(tip.dot(arc.normal).abs() < 0.0002);
            assert!(tip.x.abs() > heel.x.abs() || i == 0);
        }
        for t in [2.6, 2.75, 5.25, 5.4] {
            let pose = Pose::at(t);
            assert_eq!((pose.reach, pose.travel), (1., 0.));
        }
    }

    #[test]
    fn washer_clears_the_drivers_side_first() {
        let (mut lib, mut washer, car) = fixture();
        for side in [-1., 1.] {
            lib.meta.driver_cabins.insert(
                car.model,
                crate::library::DriverCabin {
                    seat: [side * 0.35, 0.5, 0.],
                    handle: None,
                    min: [-1.; 3],
                    max: [1.; 3],
                },
            );
            washer.install(&mut lib);
            washer.sample(car, FIRST).unwrap();
            let vertices = washer.upload().1;
            let (solid, water) = vertices.split_at(vertices.len() - DROPS * 6);
            assert!(solid.iter().any(|v| v.pos[0] * side > 0.4));
            let remaining: Vec<_> = water
                .chunks_exact(6)
                .filter(|drop| drop[0].pos != drop[2].pos)
                .collect();
            assert!(!remaining.is_empty());
            assert!(remaining.iter().all(|drop| drop[0].pos[0] * side < 0.));
        }
    }

    #[test]
    fn washer_has_no_break_in_the_linkage_or_cover_motion() {
        let (_, mut w, car) = fixture();
        let sample = |w: &mut Washer, t| {
            w.sample(car, t).unwrap();
            let vs = w.upload().1;
            vs[..vs.len() - DROPS * 6]
                .iter()
                .map(|v| Vec3::from(v.pos))
                .collect::<Vec<_>>()
        };
        let closed = sample(&mut w, 0.);
        let mut prev = closed.clone();
        for frame in 1..=960 {
            let time = frame as f32 / 120.;
            let pose = Pose::at(time);
            let next = sample(&mut w, time);
            assert_eq!(next.len(), closed.len());
            // No point on the mechanism passes 6 m/s, even during the
            // fast cross-screen wipe. The housing itself never moves.
            let jump = next
                .iter()
                .zip(&prev)
                .map(|(p, q)| p.distance(*q))
                .fold(0f32, f32::max);
            assert!(jump < 0.05, "{time}: discontinuity of {jump} m");
            assert_eq!(next[0], closed[0]);
            if pose.lift > 0. {
                assert_eq!(pose.hatch, 1.);
            }
            if pose.fold > 0. {
                assert_eq!(pose.lift, 1.);
            }
            if pose.travel != 0. {
                assert_eq!(pose.reach, 1.);
            }
            prev = next;
        }
        assert_eq!(prev, closed);
        for t in [0.25, 0.8, 1.6, 2.35] {
            let a = sample(&mut w, t);
            let b = sample(&mut w, DURATION - t);
            assert!(a.iter().zip(&b).all(|(p, q)| p.distance(*q) < 0.0001));
        }
    }

    #[test]
    fn washer_deploys_wets_both_sides_wipes_and_retracts() {
        let (lib, mut w, car) = fixture();
        let (start, unused) = w.upload();
        assert!(unused.is_empty());
        let original = lib.vertices.clone();
        let mut out = vec![car];
        w.start(7);
        w.advance(0.2, &[(7, 0)], &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[1].pos, car.pos);
        assert_eq!(out[1].rot, car.rot);
        let tip = |w: &Washer| {
            w.vertices[..w.vertices.len() - 6 * DROPS]
                .iter()
                .map(|v| v.pos[1])
                .fold(0f32, f32::max)
        };
        let partial = tip(&w);
        w.start(7);
        w.advance(f64::from(START) - 0.2, &[(7, 0)], &mut out);
        assert!(tip(&w) > partial + 0.2);
        let wet = |w: &Washer| {
            w.vertices[w.vertices.len() - 6 * DROPS..]
                .chunks_exact(6)
                .filter(|d| d[0].pos != d[2].pos)
                .map(|d| d[0].pos[0])
                .collect::<Vec<_>>()
        };
        assert_eq!(wet(&w).len(), DROPS);
        for (time, sign) in [(FIRST, -1.), (SECOND, 1.)] {
            w.sample(car, time).unwrap();
            let (offset, verts) = w.upload();
            assert_eq!(offset, start);
            assert_eq!(offset + verts.len(), lib.vertices.len());
            assert!(verts.iter().all(|v| v.pos.iter().all(|x| x.is_finite())
                && (v.tag & 0xffff) < lib.materials.len() as u32));
            assert!(verts[verts.len() - 6 * DROPS - 1].pos[0] * sign > 0.4);
            if sign < 0. {
                assert!(!wet(&w).is_empty() && wet(&w).iter().all(|&x| x > 0.));
            } else {
                assert!(wet(&w).is_empty());
            }
        }
        w.advance(DURATION as f64, &[(7, 0)], &mut out);
        let shut = w.vertices.clone();
        assert!(!shut.is_empty() && wet(&w).is_empty());
        w.advance(0.2, &[(7, 0)], &mut out);
        assert!(w.upload().1.is_empty());
        assert_eq!(lib.vertices, original);
        w.start(7);
        w.advance(0.1, &[(8, 0)], &mut out);
        assert!(w.upload().1.is_empty());
        assert!(w.sample(car, DURATION).is_some());
        assert_eq!(w.vertices, shut);
        w.sample(car, 0.).unwrap();
        assert_eq!(w.vertices, shut);
    }
}
